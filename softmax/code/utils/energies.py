import torch


def compute_U_cm(cm, ref_cm):
	return torch.triu((cm - ref_cm)**2.).sum()

def compute_U_am(am, ref_am):
	return torch.triu((torch.log(am) - torch.log(ref_am))**2.).sum()

#energia calcolata dai logits strutturali		#cross entropy
def compute_U_structure_ce(structure_logits, ref_structure_tokens):
    """
    Cross-entropy between the predicted structure-token distribution
    and the structure-token sequence of the reference structure.

    structure_logits:	
        [B, L, V]	#[1 proteina, lunghezza proteina, 4096 token di struttura]

    ref_structure_tokens:
        [B, L] integer structure-token IDs
    """

    B, L, V = structure_logits.shape				#assegno dimensioni

    # .float() is NOT cosmetic. predict_structure_logits runs under bfloat16
    # autocast, so without it cross_entropy returns a bfloat16 SCALAR, whose
    # spacing at the magnitude this takes (~2.4 nats) is 2**-6 = 0.015625. The
    # 324x19 PTEN scan of 2026-11-18 measured a median cost of one mutation of
    # 0.031 = TWO of those steps, so the whole energy landed on 26 distinct
    # values for 6156 mutants, 38% of them sharing one. Unlike U_am, which sums
    # 52326 squared terms and so ends up far from any representable boundary,
    # this is a single mean over L positions and is quantised by its own output
    # dtype. The cast costs nothing (one [B*L, V] softmax in fp32) and keeps the
    # graph, so the gradient the sampler needs is unchanged.
    return torch.nn.functional.cross_entropy(		#esegue softmax internamente: −log(softmax(x))
        structure_logits.reshape(B * L, V).float(),	#trasformo [B, L, V] in [B*L, V] perche cross_entropy richiede [number_of_examples(siti), number_of_classes(tokens)]
        ref_structure_tokens.reshape(B * L),		#target [1, 58]-> [58] perche cross_entropy richiede [number_of_examples(siti)]
    )													#e.g. [42, 817, ..., 3901] ogni numero dice quale è token strutturale corretto per quella posizione




def compute_entropy(p, eps=1.0e-9):
	return (-p*torch.log(p+eps)).sum(axis=-1).sum()


""" ########################### """
""" ########## EXTRA ########## """
""" ########################### """

def compute_FoC(cm, ref_cm):
	DoC = 0
	for row in range(len(cm)-2):
		DoC += abs(cm[row, row+2:] - ref_cm[row, row+2:]).sum()
	norm = torch.sum(cm + ref_cm) - (3*len(cm)-2)*2
	return DoC / norm




# --------------------------------------------------------------------------- #
# U = f(U_am): the attention energy read as the RMSD (in angstroms) that the   #
# log-quadratic fit of 2026-12-11 predicts for it (monte_carlo/               #
# fit_u_of_rmsd.py, all temperatures + 879 homologues, randoms held out):     #
#                                                                             #
#     ln U_am = a + b x + c x^2,   x = ln r,   c < 0                          #
#                                                                             #
# Inverted on its increasing branch (x below the maximum x* = -b/2c):         #
#                                                                             #
#     x = (-b + sqrt(b^2 + 4c(ln U_am - a))) / (2c)                           #
#                                                                             #
# and dr/dU_am = r / (U_am * sqrt(disc)), so the gradient is f'(U) grad U_am: #
# same direction as U_am's, rescaled, no decode needed. Two guards:           #
#  - above r_cap (default 25 A, U_am ~ 3.6e4 for the default fit) the form    #
#    turns towards its maximum (r* = 33 A, U* = 4.5e4) and then over, where   #
#    it would order sequences backwards. It is continued LINEARLY with the    #
#    slope it has at r_cap, so f stays monotone and C1 at every U_am.         #
#  - U_am is floored at u_floor (default 1) inside the log: U_am = 0 at the   #
#    reference itself, where f' ~ U^(1/b - 1) diverges. Below the floor f is  #
#    constant, which only affects the reference sequence (any single mutant  #
#    has U_am of order 10-1000).                                              #
# --------------------------------------------------------------------------- #
LOGQUAD_DEFAULT = (6.731, 2.285, -0.3271)


def logquad_cap(a, b, c, r_cap):
	"""U_am and dr/dU_am at r_cap; refuses an r_cap at or past the maximum."""
	import math
	assert c < 0. and b > 0., f"logquad map needs b > 0 and c < 0, found b={b}, c={c}"
	x_cap = math.log(r_cap)
	slope_lnU = b + 2.*c*x_cap
	assert slope_lnU > 0., (
		f"r_cap={r_cap} is at or past the maximum of the fit (r* = {math.exp(-b/(2.*c)):.1f} A)")
	U_cap = math.exp(a + b*x_cap + c*x_cap*x_cap)
	return U_cap, r_cap/(U_cap*slope_lnU)


LOGREV_DEFAULT = (0.1216, -0.4698, 0.0660)   # ln r = p + q ln U_am + s (ln U_am)^2


def logrev_turnover(p, q, s):
	"""U_am below which the direct fit turns over (its minimum), and r there."""
	import math
	assert s > 0., f"logrev map needs s > 0, found s={s}"
	lu = -q/(2.*s)
	return math.exp(lu), math.exp(p + q*lu + s*lu*lu)


def logrev_ufloor(r0, p=LOGREV_DEFAULT[0], q=LOGREV_DEFAULT[1], s=LOGREV_DEFAULT[2]):
	"""The U_am whose predicted deviation is r0, on the increasing branch: the tolerance floor."""
	import math
	disc = q*q - 4.*s*(p - math.log(r0))
	assert disc >= 0., f"r0={r0} A is below the minimum of the direct fit"
	return math.exp((-q + math.sqrt(disc))/(2.*s))


def map_U_am_logrev(U_am, p=LOGREV_DEFAULT[0], q=LOGREV_DEFAULT[1], s=LOGREV_DEFAULT[2],
		u_floor=1.0):
	"""Differentiable r(U_am) in angstroms, from the fit taken in that direction.

	Unlike the inverted forward fit this is monotone increasing everywhere above its turnover
	(U_am ~ 35), so it needs no upper cap -- but it must be floored at or above that turnover,
	which any tolerance floor worth setting already is.
	"""
	U_min, _ = logrev_turnover(p, q, s)
	floor = max(u_floor, U_min)
	U = torch.clamp(U_am, min=floor)
	lu = torch.log(U)
	return torch.exp(p + q*lu + s*lu*lu)


def map_U_am_logquad(U_am, a=LOGQUAD_DEFAULT[0], b=LOGQUAD_DEFAULT[1], c=LOGQUAD_DEFAULT[2],
		r_cap=25.0, u_floor=1.0):
	"""Differentiable f(U_am) in angstroms. Works on a 0-d tensor or a batch."""
	U_cap, slope = logquad_cap(a, b, c, r_cap)
	U = torch.clamp(U_am, min=u_floor)
	below = U < U_cap
	# Evaluate the inverse only where it is defined, so the branch torch.where
	# discards cannot put a NaN into the backward pass.
	U_in = torch.where(below, U, torch.full_like(U, u_floor))
	disc = b*b + 4.*c*(torch.log(U_in) - a)
	r_in = torch.exp((-b + torch.sqrt(disc))/(2.*c))
	r_out = r_cap + slope*(U - U_cap)
	return torch.where(below, r_in, r_out)


# --------------------------------------------------------------------------- #
# A BANK OF ALTERNATIVE PAIR ENERGIES (2026-12-15)                             #
#                                                                              #
# The decomposition of 2026-12-15 showed that U_am is almost blind to the      #
# contact map: contacting pairs are 1.73% of the map and carry 0.9-2.1% of the #
# energy, and the per-pair contribution is a cross-hatch of bright rows at the #
# substituted positions. The supervisor's reading of the same figures is that  #
# U_am accumulates small, structurally uninformative differences over 52k      #
# pairs, and his proposal is to replace the squared difference of logarithms   #
# with a generalised sigmoid of A itself. These are the candidates, all        #
# differentiable in the attention map and so in sequence_probs.                #
#                                                                              #
# CONVENTION: every pairwise form sums torch.triu(..., 0), exactly as          #
# compute_U_am does, so the numbers are directly comparable.                   #
# --------------------------------------------------------------------------- #

def compute_U_sigmoid(am, x0=0.01, a=0.002):
	"""The supervisor's form: U = sum_ij sigma((A_ij - x0)/a). NO REFERENCE.

	A soft count of the attention entries above x0. Two things follow from the
	definition and are worth knowing before fitting it:
	  - the rows of A are normalised (measured: row sums 0.989 +- 0.134, total
	    mass 320.4 of L = 324), so the total is fixed and this measures how
	    CONCENTRATED the map is, not how much attention there is;
	  - it depends on the map only through the HISTOGRAM of its entries, so any
	    two maps with the same histogram have the same energy whatever the
	    structure. That degeneracy is the price of dropping the reference.
	It is reference-free, which is the property U_am lacks and the reason the
	natural homologues cannot be typical of U_am's ensemble.
	"""
	return torch.triu(torch.sigmoid((am - x0) / a)).sum()


def compute_U_sigmoid_ref(am, ref_am, x0=0.01, a=0.002, power=2.0):
	"""The same sigmoid read as a SOFT CONTACT MAP, against the reference:

	    U = sum_ij | sigma((A_ij - x0)/a) - sigma((A_ij^ref - x0)/a) |^power

	sigma(.) is a differentiable stand-in for "this pair is in contact", so this
	is the contact-map difference the sampler could never use (a decode is
	stochastic and non-differentiable) computed from the attention instead. It
	keeps the reference anchor but weights the pairs the threshold selects,
	rather than the near-zero entries a squared log difference amplifies.
	"""
	d = torch.sigmoid((am - x0) / a) - torch.sigmoid((ref_am - x0) / a)
	return torch.triu(d.abs() ** power).sum()


def compute_U_sqdiff(am, ref_am):
	"""U = sum_ij (A_ij - A_ij^ref)^2: the same quadratic form as U_am but in A
	rather than log A. The log is what hands the near-zero entries their weight
	(a factor of two on an entry of 1e-4 costs as much as a factor of two on one
	of 0.1), and this is the control that isolates it."""
	return torch.triu((am - ref_am) ** 2.).sum()


def compute_U_rowkl(am, ref_am, eps=1.0e-12):
	"""Row-wise KL divergence, sum_i KL(A_i^ref || A_i), renormalised per row.

	The rows of A are probability distributions, so the natural distance between
	two maps is a divergence between rows, which weights the entries that carry
	probability. A squared difference of logarithms does the opposite. Not
	symmetric in i,j, so this one is NOT triangular: it sums over full rows.
	"""
	p = ref_am / ref_am.sum(dim=-1, keepdim=True).clamp_min(eps)
	q = am / am.sum(dim=-1, keepdim=True).clamp_min(eps)
	return (p * (torch.log(p + eps) - torch.log(q + eps))).sum()


def compute_U_spectral(am, ref_am, band=3, k=40, power=2.0):
	"""U = sum over the k largest eigenvalues of (lambda_i - lambda_i^ref)^2, on the
	attention map with its near-diagonal band removed.

	Every other energy in this file is ELEMENTWISE: a sum over pairs of a function of
	(A_ij, A_ij^ref). The bounds measured on 2026-12-17 (docs/foc_match.md) say that no
	elementwise form can track Zambon's FoC better than U_am does -- not with a free
	function of A, not with a free convex function of the deviation. This one is not
	elementwise. The spectrum of A is invariant to the row and column tilts that
	[[uam-attention-decomposition]] identified as what U_am mostly counts, and the
	leading eigenvalues are the coherent, collective part of the map -- the part a
	contact map is made of.

	band: entries with |i - j| <= band are zeroed first, which is FoC's own exclusion
	      (it sums over |i - j| > 2) and removes the chain-local band that dominates A.
	k:    how many of the largest eigenvalues to keep. The spectrum is ordered
	      ascending by eigvalsh, so these are the last k.

	Differentiable: torch.linalg.eigvalsh has a backward pass. It is non-smooth only
	where two eigenvalues cross exactly; use compute_U_spectral_moments for a form that
	is polynomial in A and therefore smooth everywhere.
	"""
	L = am.shape[-1]
	idx = torch.arange(L, device=am.device)
	keep = (idx[:, None] - idx[None, :]).abs() > band
	m = keep.to(am.dtype)
	ev = torch.linalg.eigvalsh(am * m)[-k:]
	ev_ref = torch.linalg.eigvalsh(ref_am * m)[-k:]
	return ((ev - ev_ref).abs() ** power).sum()


def compute_U_spectral_moments(am, ref_am, band=3, mmax=8):
	"""The smooth cousin of compute_U_spectral: the relative deviation of the spectral
	moments tr(A^m), m = 2..mmax, which are polynomials in A (mmax-1 matrix products,
	no eigendecomposition) and carry the same information as the spectrum.

	tr(A^m) is the weighted number of closed paths of length m in the attention graph,
	so this charges for a change in the map's loop structure rather than in its entries.
	Each moment is divided by the reference's own value, so no single m dominates.
	"""
	L = am.shape[-1]
	idx = torch.arange(L, device=am.device)
	m = ((idx[:, None] - idx[None, :]).abs() > band).to(am.dtype)
	tot = am.new_zeros(())
	P, Pr = am * m, ref_am * m
	B, Br = P, Pr
	for _ in range(2, mmax + 1):
		P, Pr = P @ B, Pr @ Br
		t, tr = torch.diagonal(P).sum(), torch.diagonal(Pr).sum()
		tot = tot + ((t - tr) / tr.abs().clamp_min(1e-12)) ** 2
	return tot


def compute_U_masked(am, ref_am, mask):
	"""U_am restricted to a set of pairs, e.g. the reference's contacting ones.
	mask is a boolean LxL tensor; it is triangularised here."""
	d = (torch.log(am) - torch.log(ref_am)) ** 2.
	return torch.triu(d * mask.to(d.dtype)).sum()


def compute_U_pll(sequence_logits, tokens):
	"""Negative one-pass pseudo-log-likelihood, U = -sum_i log p(a_i | s).

	ESM3 scores every position in one forward pass conditioned on the whole
	sequence (the "wt-marginals" reading, not the L-mask-passes one), so this
	costs no more than the attention does and is differentiable in
	sequence_probs. It has NO REFERENCE ANCHOR: it is low for any sequence the
	model finds plausible, so its Boltzmann measure is not a single basin round
	one sequence, which is the structural defect of U_am that no parameter
	fixes. Use it as the second term, U = U_am + lambda * U_pll, or alone.

	sequence_logits: [L, V] or [1, L, V], BOS/EOS already stripped.
	tokens:          [L] integer amino-acid tokens of the sequence scored.
	"""
	lg = sequence_logits if sequence_logits.dim() == 2 else sequence_logits.squeeze(0)
	return torch.nn.functional.cross_entropy(
		lg.float(), tokens.to(lg.device).long(), reduction="sum")


# --------------------------------------------------------------------------- #
# THE POTTS TERM (2026-12-15)                                                  #
#                                                                              #
# E_potts(s) = - sum_i h_i(s_i) - sum_{i<j} J_ij(s_i, s_j), with h and J fitted#
# on the family alignment by monte_carlo/potts.py. Three properties U_am does  #
# not have: it is fitted to a FAMILY, so its measure is multi-modal and the    #
# natural homologues are not outliers of it by construction; its couplings     #
# carry coevolution (measured: they predict the reference decode's contacts at #
# AUC 0.76, where U_am's own per-pair contributions give 0.42-0.51); and it    #
# has no reference sequence in it at all. It costs one matrix-vector product,  #
# no ESM3 forward, and is linear-quadratic in the sequence probabilities, so   #
# the gradient-informed proposal works on it unchanged.                        #
# --------------------------------------------------------------------------- #

POTTS_AA = "ACDEFGHIKLMNPQRSTVWY-"


class PottsTerm:
	"""Loads a potts.py npz once and evaluates it on sequence_probs.

	The relaxed form is the one the discrete energy reduces to at a one-hot corner:

	    E(p) = - sum_ia p_ia h_ia - 1/2 sum_iajb p_ia J_iajb p_jb      (J_ii = 0)

	so E(onehot(s)) = E_potts(s) exactly, and dE/dp is available for free.
	"""

	def __init__(self, path, device=None, dtype=torch.float32):
		import numpy as np
		z = np.load(path, allow_pickle=True)
		h = torch.as_tensor(z["h"], dtype=dtype)
		J = torch.as_tensor(z["J"], dtype=dtype)
		self.L, self.Q = h.shape
		self.h = h.to(device) if device is not None else h
		self.J = (J.reshape(self.L * self.Q, self.L * self.Q).to(device)
			if device is not None else J.reshape(self.L * self.Q, self.L * self.Q))
		self.meta = {k: z[k] for k in ("method", "theta", "pseudo", "n_seq", "Meff")
			if k in z.files}
		self._proj = None

	def projection(self, vocab, device, dtype=torch.float32):
		"""[K, Q] matrix taking ESM3 sequence-vocabulary probabilities to amino-acid ones.
		Tokens outside the 20 amino acids (X, B, U, Z, O, <mask>, ...) map to nothing, so
		they contribute no field and no coupling rather than being silently read as a gap."""
		if self._proj is None:
			P = torch.zeros(len(vocab), self.Q, dtype=dtype, device=device)
			for k, tok in enumerate(vocab):
				if tok in POTTS_AA[:20]:
					P[k, POTTS_AA.index(tok)] = 1.0
			self._proj = P
		return self._proj

	def __call__(self, sequence_probs, vocab=None):
		"""sequence_probs: [L, K] over the ESM3 vocabulary (BOS/EOS already stripped), or
		[L, Q] already in amino-acid space."""
		p = sequence_probs
		if p.shape[-1] != self.Q:
			if vocab is None:
				raise ValueError("PottsTerm: pass vocab to project from the ESM3 vocabulary")
			p = p @ self.projection(vocab, p.device, p.dtype)
		v = p.reshape(-1)
		return -(p * self.h).sum() - 0.5 * (v @ (self.J @ v))


def compute_U_dist(D, ref_D, weight=None):
	"""U_D = sum_{i<j} (D_ij - D_ij^ref)^2, the quadratic form on the PREDICTED DISTANCE MAP.

	The structure logits already carry the geometry; the cross-entropy reads them as a
	classification over VQ tokens, which is why it knows how disturbed a site is but not
	which substitution did it. This reads them as a structure: decode the logits and compare
	distance matrices. Unlike the contact-map energy of November it needs no threshold, and
	unlike generate() it can be taken from the ARGMAX of a single forward pass, so it is
	deterministic and has no sampling schedule.

	In angstroms squared, and dominated by the long-range pairs, which are the many and the
	loosest; pass `weight` (an LxL tensor, e.g. 1/(1+D_ref) or a contact mask) to change that.
	"""
	d = (D - ref_D) ** 2.
	if weight is not None:
		d = d * weight
	return torch.triu(d, 1).sum()


def compute_U_slogit(logits, ref_logits, mode="centred"):
	"""U = sum_{i,k} (Z_ik - Z_ik^ref)^2 on the STRUCTURE LOGITS, element by element.

	The same object U_structure_ce consumes, read as U_am reads the attention map: a squared
	distance from the reference, now over the [L, 4096] matrix of per-position scores over the
	VQ structure vocabulary. It needs no decoder, no threshold and no generate(), one forward
	pass, and it is differentiable.

	GAUGE. A softmax is invariant under adding a constant to a whole row of logits, so two
	logit matrices that predict identical structure distributions can differ by any
	per-position offset, and the raw form charges for that difference. Three readings:
	  raw       sum (Z - Z_ref)^2, as written. Keep it to see how much the gauge carries.
	  centred   each row's mean removed first. The default: it is the raw form with the one
	            direction that means nothing projected out.
	  logprob   sum (log p - log p_ref)^2 with p = softmax(Z), which is gauge-fixed by
	            construction and is exactly U_am's functional form on another object.
	float32 throughout: predict_structure_logits runs under bfloat16 autocast.
	"""
	a, b = logits.float(), ref_logits.float()
	if mode == "centred":
		a = a - a.mean(dim=-1, keepdim=True)
		b = b - b.mean(dim=-1, keepdim=True)
	elif mode == "logprob":
		a = torch.log_softmax(a, dim=-1)
		b = torch.log_softmax(b, dim=-1)
	elif mode != "raw":
		raise ValueError(f"compute_U_slogit: unknown mode {mode!r}")
	return ((a - b) ** 2.).sum()


def soft_abs(d, eta=1e-3):
	"""sqrt(d^2 + eta^2) - eta: |d| everywhere except within eta of zero, where it is the
	parabola d^2/(2 eta). A differentiable absolute value with no kink at the origin."""
	return torch.sqrt(d * d + eta * eta) - eta


def compute_U_softthresh(d, tau=0.0, k=100.0, eta=1e-3, power=2.0):
	"""Marco's DEADBAND energy, 2026-12-16:

	    E = sum_ij [ (1/k) log(1 + exp(k (sqrt(delta_ij + eta^2) - eta - tau))) ]^power

	with delta_ij = d_ij^2, i.e. a soft absolute value of the per-element deviation, a
	threshold tau subtracted, and the result passed through a softplus so that everything
	below tau costs (almost) nothing before it is squared.

	WHAT IT TESTS. The supervisor's objection to U_am is that its growth is noise summed over
	~1e6 entries. This is that objection written as an energy: raise tau and the many tiny
	deviations stop being charged, so if the structural signal survives while the energy's
	magnitude collapses, the objection was right; if the signal goes with the magnitude, it
	was not. Unlike a split-half test it cannot be fooled by the sum of non-negative terms.

	LIMITS, both exact and worth checking in any caller:
	  tau = 0, eta -> 0, k -> inf   gives sum |d|^power, i.e. U_am itself at power 2;
	  k -> 0                        flattens towards a constant (softplus -> log 2 / k).
	`d` is the deviation already taken: log A - log A_ref for the attention map, Z - Z_ref
	for the structure logits. torch.nn.functional.softplus(x, beta=k) is exactly
	(1/k) log(1 + exp(k x)) and does not overflow, which the literal expression does for
	k * x above ~90 in float32.
	"""
	import torch.nn.functional as F
	return (F.softplus(soft_abs(d, eta) - tau, beta=k) ** power).sum()


def compute_U_deadband_am(am, ref_am, tau=0.0, k=4.7515, eta=0.00631, power=2.0):
	"""The deadband (compute_U_softthresh) on the ATTENTION map's deviation, over the upper
	triangle only -- the same entries compute_U_am sums.

	    d_ij = log A_ij - log A^ref_ij,   i <= j
	    E    = sum [ softplus_k(soft_abs(d_ij, eta) - tau) ]^power

	The lower triangle must be EXCLUDED by indexing, not zeroed: softplus(0 - tau) is
	log(2)/k at tau = 0, not 0, so a zeroed half would contribute a constant over L^2/2
	entries. Defaults are the values the 16 December grid scored on PTEN (k_scaled 3 and
	eta_frac 0.01 in units of q_0.9(|d|) = 0.631).

	NO EXTRA FORWARD PASS: the caller already has `am` for U_am, so this term is free in
	the way the sigmoid on the structure logits is not.
	"""
	L = am.shape[-1]
	iu = torch.triu_indices(L, L, offset=0, device=am.device)
	d = torch.log(am[iu[0], iu[1]].clamp_min(1e-12)) - torch.log(ref_am[iu[0], iu[1]].clamp_min(1e-12))
	return compute_U_softthresh(d, tau=tau, k=k, eta=eta, power=power)


def compute_U_sigref_logit(z, ref_z, x0, a, power=1.0):
	"""The reference-anchored sigmoid on the CENTRED structure logits:

	    U = sum_ik | sigma((Z_ik - x0)/a) - sigma((Z_ik^ref - x0)/a) |^power

	A soft indicator of "this position predicts this structure token", differenced against
	the reference: the same shape as Zambon's contact-map energy, on the model's own
	structural prediction, with no decoder and no sampling schedule. Both arguments must
	already have their per-position mean removed (the softmax gauge), which is what the
	caller does; `power` 1 beat 2 at every grid point measured on 2026-12-16.
	"""
	return (torch.sigmoid((z - x0) / a) - torch.sigmoid((ref_z - x0) / a)).abs().pow(power).sum()
