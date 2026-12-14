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
