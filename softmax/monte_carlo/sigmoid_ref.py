"""
The generalised sigmoid READ AGAINST THE REFERENCE, and its best parameters, on both objects:
the attention map (U_am's object) and the structure logits (U_slogit's object).

    U(x0, a, p) = sum_ij | sigma((v_ij - x0)/a) - sigma((v_ij^ref - x0)/a) |^p

sigma(.) is a differentiable stand-in for "this entry is switched on", so U is a SOFT
CONTACT-MAP DIFFERENCE: the same shape as Zambon's energy, computed on an object the model
hands us directly, with no decoder, no threshold and no sampling schedule. Three spaces:

  am        the symmetrised attention map A_ij, upper triangle. What U_am reads.
  sprob     the structure-token probabilities softmax(Z)_ik over the [L, 4096] matrix. Bounded
            in [0, 1] and gauge-free, so it is the honest analogue of the attention case: a
            soft indicator of which structure token each position predicts, and the energy is
            then a soft Hamming distance in structure-token space.
  sclogit   the centred structure logits themselves, for the reader who wants the supervisor's
            form applied literally to Z. Centred because a softmax is invariant under a
            per-position offset and the raw form charges for it (raw vs centred differ by up
            to 87% per frame, measured 2026-12-16).

WHY A GRID AND NOT A FIT. U is not differentiable in (x0, a) in any useful closed form, the
criteria are rank statistics, and the whole surface is wanted anyway: the SIGN of the
correlation flips with x0 (measured for the reference-free form), so a local optimiser would
land wherever it started. The grid is cheap because the sigmoids cost nothing beside the ESM3
forward pass that produced v.

WHERE THE GRID COMES FROM. x0 is placed at QUANTILES OF THE REFERENCE'S OWN ENTRIES, not on an
absolute scale, so the same grid is meaningful in all three spaces (A spans 1e-7 to 1,
probabilities are nearly all 0, centred logits are signed). a is a fraction of the reference's
own spread, q(0.999) - q(0.5). Both are reported in absolute units too.

THE CRITERIA, as in energy_forms.py, and NOT linearity (that is free -- see that script's
header):
  (a) partial Spearman of U with the decode RMSD GIVEN the Hamming distance;
  (b) nat pct, where the natural homologues sit in the sampled ensemble at matched Hd;
  (c) AUC naturals vs random mutants at matched Hd.
A reference-anchored form cannot pass (b) -- it is a distance from one sequence -- so read (b)
as a tie-break and (a)/(c) as the targets.

Subcommands
  score   GPU, astaroth. Two forwards per frame (attention, structure logits). Writes one
          column per (space, x0, a, p).
  fit     CPU. Ranks every grid point under each criterion, per space, and writes the table.
  plot    CPU. The criteria as a surface in (x0, a), one row per space.

Usage
  nohup python -u sigmoid_ref.py score --ref pten_1d5r \
      --frames energy_rmsd/forms_frames.tsv --out energy_rmsd/sigref_scores.csv \
      > sigref_score.log 2>&1 &
  python -u sigmoid_ref.py fit  --scores energy_rmsd/sigref_scores.csv
  python -u sigmoid_ref.py plot --scores energy_rmsd/sigref_scores.csv
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.abspath(os.path.join(HERE, "..", "code"))
CUSTOMS_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "customs"))
for _p in (HERE, CODE_DIR, CUSTOMS_DIR, os.path.join(CODE_DIR, "tests")):
	if _p not in sys.path:
		sys.path.insert(0, _p)

# quantiles of the REFERENCE's own entries at which the threshold is placed, and the width as
# a fraction of the reference's own spread q(0.999) - q(0.5)
Q_GRID = (0.50, 0.80, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999)
A_FRAC = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
POWERS = (1, 2)
SPACES = ("am", "sprob", "sclogit")

# The DEADBAND family (Marco, 2026-12-16): the same three objects read as DEVIATIONS from the
# reference, with everything below tau costing nothing. tau at quantiles of the deviation's own
# distribution, measured on a calibration subset; k (the softplus sharpness) and eta (the width
# of the parabola that replaces the kink at zero) in units of that distribution's q(0.9).
DSPACES = ("dam", "dsclogit", "dslogprob")
TAU_Q = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999)
K_SCALED = (3.0, 30.0, 300.0)
ETA_FRAC = (0.01, 0.1)


def grid_for(v_ref, q_grid=Q_GRID, a_frac=A_FRAC):
	"""(x0, a) in absolute units, from the reference's own distribution."""
	qs = np.quantile(v_ref, q_grid)
	spread = float(np.quantile(v_ref, 0.999) - np.quantile(v_ref, 0.5))
	if spread <= 0:
		spread = float(np.std(v_ref)) or 1.0
	return [(float(q), float(f * spread), q_lab, f)
		for q, q_lab in zip(qs, q_grid) for f in a_frac]


def colname(space, q_lab, frac, power):
	return f"{space}_q{q_lab:g}_f{frac:g}_p{power}"


def dcolname(space, tau_q, k_s, eta_f):
	return f"{space}_t{tau_q:g}_k{k_s:g}_e{eta_f:g}"


# --------------------------------------------------------------------------------- score
def cmd_score(args):
	import pandas as pd
	import torch
	from references import get_reference
	from classes.rate_sampler import ExtendedProteinRateSampler
	from classes.ExtendedProtein import ExtendedProtein
	from utils.energies import compute_U_am, compute_U_slogit, compute_U_softthresh

	_, ref = get_reference(args.ref)
	L = len(ref)
	frames = pd.read_csv(os.path.join(HERE, args.frames), sep="\t", dtype={"T": str})
	if (frames.seq.str.len() != L).any():
		raise SystemExit(f"{args.frames} holds sequences that are not {L} long: wrong --ref?")
	if "spacing" not in frames.columns:
		frames["spacing"] = "sampled"
	if args.n and args.n < len(frames):
		frames = frames.sample(args.n, random_state=args.seed).reset_index(drop=True)
	device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
	if device.type != "cuda":
		raise SystemExit("no GPU: run this on astaroth.")

	sampler = ExtendedProteinRateSampler(config_settings={})
	sampler.model.to(device)
	model = sampler.model
	iu = torch.triu_indices(L, L, offset=0, device=device)
	wanted = args.spaces.split(",")
	spaces = [s for s in SPACES if s in wanted]
	q_grid = tuple(float(x) for x in args.q_grid.split(",")) if args.q_grid else Q_GRID
	a_frac = tuple(float(x) for x in args.a_frac.split(",")) if args.a_frac else A_FRAC
	dspaces = [s for s in DSPACES if s in wanted]

	def values(seq):
		"""One attention forward and one structure-logit forward; the three spaces come out
		of them with no further model call."""
		ep = ExtendedProtein(sequence=seq, requires_grad=False, device=device)
		ep.expand()
		p = ep.get_probs()
		with torch.no_grad():
			am = model.predict_attention(sequence_probs=p).float()
			lg = model.predict_structure_logits(sequence_probs=p)[1:-1].float()
		out = {"am": am[iu[0], iu[1]]}
		if "sprob" in spaces:
			out["sprob"] = torch.softmax(lg, dim=-1).reshape(-1)
		if "sclogit" in spaces or "dsclogit" in dspaces:  # dsclogit reuses this vector
			out["sclogit"] = (lg - lg.mean(-1, keepdim=True)).reshape(-1)
		if "dam" in dspaces:
			out["dam"] = torch.log(am[iu[0], iu[1]].clamp_min(1e-12))
		if "dslogprob" in dspaces:
			out["dslogprob"] = torch.log_softmax(lg, dim=-1).reshape(-1)
		return out, am, lg

	v_ref, am_ref, lg_ref = values(ref)
	grids = {}
	for sp in spaces:
		# the quantiles are taken on a subsample: 1.3M entries is plenty and np.quantile on
		# the whole of it for every space is the only slow step here
		x = v_ref[sp].cpu().numpy()
		x = x if x.size <= 2_000_000 else np.random.default_rng(0).choice(x, 2_000_000, False)
		grids[sp] = grid_for(x, q_grid, a_frac)
		print(f"# {sp}: {v_ref[sp].numel()} entries, x0 "
			f"{grids[sp][0][0]:.4g} to {grids[sp][-1][0]:.4g}, "
			f"a {min(g[1] for g in grids[sp]):.4g} to {max(g[1] for g in grids[sp]):.4g}",
			flush=True)
	# --- the deadband family: tau has to be calibrated on the DEVIATIONS, which need frames.
	# A handful spread evenly through the file is plenty: the quantiles of |d| move by a few
	# per cent between frames while tau moves by decades across the grid.
	dgrids, dnames = {}, {"dam": "dam", "dsclogit": "sclogit", "dslogprob": "dslogprob"}
	if dspaces:
		# the reference itself must not calibrate anything: its deviations are all zero and
		# it would drag every quantile down by its share of the calibration set
		cal = frames[frames.spacing != "reference"].reset_index(drop=True)
		pick = cal.iloc[np.linspace(0, len(cal) - 1, min(args.calib, len(cal)), dtype=int)]
		qs = {sp: [] for sp in dspaces}
		for fr in pick.itertuples(index=False):
			v, _, _ = values(fr.seq)
			for sp in dspaces:
				key = dnames[sp]
				d = (v[key] - v_ref[key]).abs()
				qs[sp].append(torch.quantile(
					d[torch.randperm(d.numel(), device=device)[:1_000_000]],
					torch.tensor(TAU_Q + (0.9,), device=device, dtype=d.dtype)).cpu().numpy())
		for sp in dspaces:
			m = np.mean(np.stack(qs[sp]), axis=0)
			scale = float(m[-1]) or 1.0
			dgrids[sp] = [(float(m[i]), kk / scale, ee * scale, TAU_Q[i], kk, ee)
				for i in range(len(TAU_Q)) for kk in K_SCALED for ee in ETA_FRAC]
			print(f"# {sp}: |d| q(0.9) = {scale:.4g}, tau {m[0]:.4g} to {m[-2]:.4g} "
				f"over {len(pick)} calibration frames", flush=True)

	ncol = sum(len(grids[sp]) for sp in spaces) * len(POWERS) + sum(
		len(dgrids[sp]) for sp in dspaces)
	print(f"# {args.ref}, L={L}, {len(frames)} frames, {ncol} grid columns", flush=True)
	# the reference's own sigmoids, once: they do not depend on the frame, and recomputing
	# them 1801 times is the only part of this that would cost real GPU time
	with torch.no_grad():
		s_ref = {sp: [torch.sigmoid((v_ref[sp] - x0) / a) for x0, a, _, _ in grids[sp]]
			for sp in spaces}

	rows, checked = [], False
	for n, fr in enumerate(frames.itertuples(index=False)):
		v, am, lg = values(fr.seq)
		rec = dict(frame_id=fr.frame_id, label=fr.label, T=fr.T, group=fr.spacing,
			Hd=int(fr.Hd), U_logged=float(fr.U))
		rec["U_am"] = float(compute_U_am(am, am_ref))
		rec["U_slogit_centred"] = float(compute_U_slogit(lg, lg_ref, "centred"))
		with torch.no_grad():
			for sp in spaces:
				for k, (x0, a, q_lab, frac) in enumerate(grids[sp]):
					d = (torch.sigmoid((v[sp] - x0) / a) - s_ref[sp][k]).abs()
					for p in POWERS:
						rec[colname(sp, q_lab, frac, p)] = float(
							d.sum() if p == 1 else (d ** p).sum())
			for sp in dspaces:
				dev = v[dnames[sp]] - v_ref[dnames[sp]]
				for tau, kk, ee, tq, ks, ef in dgrids[sp]:
					rec[dcolname(sp, tq, ks, ef)] = float(
						compute_U_softthresh(dev, tau=tau, k=kk, eta=ee, power=2.0))
		if not checked and "dam" in dspaces and rec["U_am"] > 0:
			# the deadband's own limit check: tau = 0 with the sharpest k is U_am itself
			c = dcolname("dam", 0.0, max(K_SCALED), min(ETA_FRAC))
			print(f"# limit check, tau=0 sharpest k: {c} = {rec[c]:.6g} vs U_am "
				f"{rec['U_am']:.6g}, ratio {rec[c] / rec['U_am']:.4f}", flush=True)
			checked = True
		rows.append(rec)
		if (n + 1) % 25 == 0:
			print(f"  {n + 1}/{len(frames)}", flush=True)

	out = pd.DataFrame(rows)
	path = os.path.join(HERE, args.out)
	out.to_csv(path, index=False)
	# the grid itself, so `fit` can print absolute x0 and a without a GPU
	np.savez(path.replace(".csv", "_grid.npz"),
		**{sp: np.array([(x0, a, q, f) for x0, a, q, f in grids[sp]]) for sp in spaces},
		**{sp: np.array([(t, k, e, tq, ks, ef) for t, k, e, tq, ks, ef in dgrids[sp]])
			for sp in dspaces})
	print(f"wrote {args.out} ({len(out)} rows, {len(out.columns)} columns) and its _grid.npz")


# ----------------------------------------------------------------------------- fit / plot
def _load(args):
	import pandas as pd
	from energy_forms import load_joined
	d = pd.read_csv(os.path.join(HERE, args.scores), low_memory=False)
	ref = load_joined(args.frames_glob, args.scores_glob)[
		["frame_id", "rmsd_xtal", "rmsd_ref", "plddt"]]
	d = d.merge(ref, on="frame_id", how="left")
	gp = os.path.join(HERE, args.scores.replace(".csv", "_grid.npz"))
	grids = {}
	if os.path.exists(gp):
		z = np.load(gp)
		for sp in z.files:
			for row in z[sp]:
				if len(row) == 4:				# sigmoid: x0, a, quantile, fraction
					x0, a, q, f = row
					grids[colname(sp, q, f, 1)] = (x0, a)
					grids[colname(sp, q, f, 2)] = (x0, a)
				else:					# deadband: tau, k, eta, and their labels
					tau, kk, _ee, tq, ks, ef = row
					grids[dcolname(sp, tq, ks, ef)] = (tau, kk)
	return d, grids


class Criteria:
	"""The three criteria, with everything that does not depend on the energy precomputed.

	energy_forms.py computes the same numbers by iterating over the frames in pandas, which
	is fine for a dozen energies and far too slow for a few hundred grid points: the matched
	Hd neighbourhoods are the same for every column, so they are built once here as boolean
	masks and every energy is then three matrix comparisons.
	"""

	def __init__(self, d, window=10):
		self.d = d
		self.s = d[d.group == "sampled"].reset_index(drop=True)
		nat = d[d.group == "natural"]
		rnd = d[d.group == "random"]
		self.nat_idx = nat.index.to_numpy()
		self.rnd_idx = rnd.index.to_numpy()
		dh_s = np.abs(nat.Hd.to_numpy()[:, None] - self.s.Hd.to_numpy()[None, :])
		self.near_s = dh_s <= window			# [n_nat, n_sampled]
		self.near_s_ok = self.near_s.sum(1) >= 20
		dh_r = np.abs(nat.Hd.to_numpy()[:, None] - rnd.Hd.to_numpy()[None, :])
		self.near_r = dh_r <= window			# [n_nat, n_random]
		self.r = self.s.rmsd_ref.to_numpy()
		self.hd = self.s.Hd.to_numpy()
		from scipy.stats import rankdata
		self.rank_r = rankdata(self.r)
		rz = rankdata(self.hd)
		self.A = np.c_[np.ones_like(rz), rz]
		self.resid_r = self._resid(self.rank_r)

	def _resid(self, a):
		return a - self.A @ np.linalg.lstsq(self.A, a, rcond=None)[0]

	def row(self, col):
		from scipy.stats import rankdata, pearsonr, spearmanr
		v = self.s[col].to_numpy(dtype=float)
		if not np.isfinite(v).all() or np.std(v) == 0:
			return None
		par = float(pearsonr(self._resid(rankdata(v)), self.resid_r).statistic)
		allv = self.d[col].to_numpy(dtype=float)
		a_nat = allv[self.nat_idx][:, None]
		# (b) where each natural sits inside the sampled frames of its own Hd band
		lt = (a_nat > v[None, :]) & self.near_s
		cnt = self.near_s.sum(1)
		pct = 100.0 * lt.sum(1)[self.near_s_ok] / np.maximum(cnt[self.near_s_ok], 1)
		# (c) naturals against random mutants of the same Hd
		rv = allv[self.rnd_idx][None, :]
		wins = ((rv > a_nat) & self.near_r).sum() + 0.5 * ((rv == a_nat) & self.near_r).sum()
		tot = self.near_r.sum()
		return dict(energy=col,
			rho_ref=float(spearmanr(v, self.r).statistic),
			partial_Hd=par,
			nat_pct=float(pct.mean()) if pct.size else np.nan,
			auc=float(wins / tot) if tot else np.nan,
			rel_range=float((v.max() - v.min()) / abs(v.mean())))


def cmd_fit(args):
	import pandas as pd
	d, grids = _load(args)
	cols = [c for c in d.columns
		if (c.split("_")[0] in SPACES + DSPACES or c.startswith("U_")) and c != "U_logged"]
	print(f"{len(d)} frames: " + ", ".join(f"{g} {int((d.group == g).sum())}"
		for g in d.group.unique()) + f"; {len(cols)} energies\n")
	crit = Criteria(d)
	out = []
	for c in cols:
		r = crit.row(c)
		if r:
			r["x0"], r["a"] = grids.get(c, (np.nan, np.nan))
			out.append(r)
	t = pd.DataFrame(out)
	t["space"] = [c.split("_")[0] if c.split("_")[0] in SPACES + DSPACES else "baseline"
		for c in t.energy]
	t["abs_partial"] = t.partial_Hd.abs()
	for sp in list(SPACES) + list(DSPACES) + ["baseline"]:
		g = t[t.space == sp]
		if not len(g):
			continue
		print(f"=== {sp}: best 10 by |partial given Hd| (of {len(g)})")
		print(f"{'energy':>28s} {'x0':>10s} {'a':>10s} {'rho(r)':>8s} {'partial':>8s} "
			f"{'nat pct':>8s} {'AUC':>6s} {'rel.range':>10s}")
		for _, r in g.sort_values("abs_partial", ascending=False).head(10).iterrows():
			print(f"{r.energy:>28s} {r.x0:10.4g} {r.a:10.4g} {r.rho_ref:8.3f} "
				f"{r.partial_Hd:8.3f} {r.nat_pct:8.1f} {r.auc:6.3f} {r.rel_range:10.4f}")
		if sp != "baseline":
			print(f"--- {sp}: best 5 by AUC naturals vs random")
			for _, r in g.sort_values("auc", ascending=False).head(5).iterrows():
				print(f"{r.energy:>28s} {r.x0:10.4g} {r.a:10.4g} {r.rho_ref:8.3f} "
					f"{r.partial_Hd:8.3f} {r.nat_pct:8.1f} {r.auc:6.3f} {r.rel_range:10.4f}")
		print()
	t.sort_values(["space", "abs_partial"], ascending=[True, False]).to_csv(
		os.path.join(HERE, args.out_table), index=False)
	print(f"wrote {args.out_table}")
	print("read it with U_am and U_slogit_centred (space 'baseline') as the two things to beat;"
		"\nnat pct 100 means the naturals are outliers at the TOP, which every "
		"reference-anchored form is expected to give.")


def cmd_plot(args):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import pandas as pd
	t_all = pd.read_csv(os.path.join(HERE, args.out_table))
	base = {r.energy: r for _, r in t_all[t_all.space == "baseline"].iterrows()}
	t = t_all[t_all.space.isin(SPACES + DSPACES)]
	spaces = [sp for sp in SPACES + DSPACES if (t.space == sp).any()]
	fig, ax = plt.subplots(len(spaces), 3, figsize=(13, 3.6 * len(spaces)), squeeze=False)
	for i, sp in enumerate(spaces):
		g = t[t.space == sp]
		for j, (col, lab) in enumerate((("partial_Hd", "partial $\\rho$(r) given Hd"),
				("auc", "AUC naturals vs random"), ("nat_pct", "naturals' percentile"))):
			if sp in DSPACES:
				# one family only: x is tau, the colour is the softplus sharpness k
				sc = ax[i][j].scatter(g.x0, g[col], c=np.log10(g.a), marker="s", s=26,
					cmap="viridis", label="deadband")
			else:
				for p, mk in ((1, "o"), (2, "^")):
					h = g[g.energy.str.endswith(f"_p{p}")]
					sc = ax[i][j].scatter(h.x0, h[col], c=np.log10(h.a), marker=mk, s=26,
						cmap="viridis", label=f"power {p}")
			ax[i][j].set_xscale("log" if (g.x0 > 0).all() else "symlog")
			ax[i][j].set_xlabel(r"$\tau$" if sp in DSPACES else "$x_0$", fontsize=9)
			ax[i][j].set_ylabel(lab, fontsize=9)
			ax[i][j].tick_params(labelsize=8)
			if j == 0:
				ax[i][j].set_title(sp, fontsize=10, loc="left")
			if col == "auc":
				ax[i][j].axhline(0.5, color="#999999", lw=0.8)
			# the two energies to beat, as lines
			for nm, st in (("U_am", "--"), ("U_slogit_centred", ":")):
				if nm in base and np.isfinite(base[nm][col]):
					ax[i][j].axhline(base[nm][col], color="#b4654a", ls=st, lw=1.0,
						label=nm if (i == 0 and j == 0) else None)
		ax[i][0].legend(fontsize=8)
		fig.colorbar(sc, ax=ax[i][2],
			label="$\\log_{10} k$" if sp in DSPACES else "$\\log_{10} a$")
	fig.suptitle(args.title or "the reference-anchored sigmoid, over its (x0, a) grid",
		fontsize=11)
	fig.tight_layout()
	out = os.path.join(HERE, args.out)
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	fig.savefig(out, dpi=170, bbox_inches="tight")
	plt.close(fig)
	print("wrote", out)


# The functional form of every energy, for the caption block under the scatter. A is the
# symmetrised attention map, Z the structure logits, p = softmax(Z), C the contact map of the
# argmax decode, D its CA distance map; "ref" is always the reference sequence's own value.
FORMULAS = {
	"FoC": r"$\sum_{|i-j|>2}|C_{ij}-C^{r}_{ij}| \,/\, \sum (C+C^{r})$  (Zambon)",
	"U_cm": r"$\sum_{i\leq j}(C_{ij}-C^{r}_{ij})^2$",
	"U_D": r"$\sum_{i<j}(D_{ij}-D^{r}_{ij})^2$",
	"U_D_inv": r"$\sum_{i<j}(D_{ij}-D^{r}_{ij})^2/(1+D^{r}_{ij})$",
	"U_D_contacts": r"$\sum_{i<j}(D_{ij}-D^{r}_{ij})^2\,[D^{r}_{ij}<8\,$A$]$",
	"U_am": r"$\sum_{i\leq j}(\log A_{ij}-\log A^{r}_{ij})^2$",
	"U_sqdiff": r"$\sum_{i\leq j}(A_{ij}-A^{r}_{ij})^2$",
	"U_rowkl": r"$\sum_i \mathrm{KL}(A_i \,\|\, A^{r}_i)$",
	"U_contacts": r"$\sum_{i\leq j}(\log A_{ij}-\log A^{r}_{ij})^2\,[\,ij$ in contact$\,]$",
	"U_slogit_raw": r"$\sum_{ik}(Z_{ik}-Z^{r}_{ik})^2$",
	"U_slogit_centred": r"$\sum_{ik}(\tilde Z_{ik}-\tilde Z^{r}_{ik})^2$, row mean removed",
	"U_slogit_logprob": r"$\sum_{ik}(\log p_{ik}-\log p^{r}_{ik})^2$",
	"U_pll": r"$-\sum_i \log p(a_i \,|\, s)$  (pseudo-likelihood)",
	"U_potts": r"$-\sum_i h_i(a_i) - \frac{1}{2}\sum_{ij} J_{ij}(a_i,a_j)$  (DCA)",
	"row_entropy": r"$-\frac{1}{L}\sum_i \sum_j \bar A_{ij}\log \bar A_{ij}$",
	"sum_sq": r"$\sum_{i\leq j} A_{ij}^2$",
	"mass": r"$\sum_{ij} A_{ij}$",
	"dam_tau0": r"$\tau=q_{0}$ of $|\delta|$",
	"dam_tau0.5": r"$\tau=q_{0.5}$ of $|\delta|$",
	"dam_tau0.8": r"$\tau=q_{0.8}$ of $|\delta|$",
	"dam_tau0.9": r"$\tau=q_{0.9}$ of $|\delta|$",
	"dam_tau0.95": r"$\tau=q_{0.95}$ of $|\delta|$",
	"dam_tau0.99": r"$\tau=q_{0.99}$ of $|\delta|$",
	"dam_tau0.999": r"$\tau=q_{0.999}$ of $|\delta|$",
	"dam_k30_tau0": r"$\tau=q_{0}$",
	"dam_k30_tau0.5": r"$\tau=q_{0.5}$",
	"dam_k30_tau0.8": r"$\tau=q_{0.8}$",
	"dam_k30_tau0.9": r"$\tau=q_{0.9}$",
	"dam_k30_tau0.95": r"$\tau=q_{0.95}$",
	"dam_k30_tau0.99": r"$\tau=q_{0.99}$",
	"dam_k30_tau0.999": r"$\tau=q_{0.999}$",
	"dam_k300_tau0": r"$\tau=q_{0}$",
	"dam_k300_tau0.5": r"$\tau=q_{0.5}$",
	"dam_k300_tau0.8": r"$\tau=q_{0.8}$",
	"dam_k300_tau0.9": r"$\tau=q_{0.9}$",
	"dam_k300_tau0.95": r"$\tau=q_{0.95}$",
	"dam_k300_tau0.99": r"$\tau=q_{0.99}$",
	"dam_k300_tau0.999": r"$\tau=q_{0.999}$",
	"sclogit_q0.5_f0.3_p1": r"$x_0=1.36$, $a=4.168$",
	"sclogit_q0.9_f0.3_p1": r"$x_0=9.06$, $a=4.168$",
	"sclogit_q0.99_f0.3_p1": r"$x_0=12.16$, $a=4.168$",
	"sclogit_q0.999_f0.3_p1": r"$x_0=15.25$, $a=4.168$",
	"sclogit_q0.9995_f0.3_p1": r"$x_0=16.42$, $a=4.168$",
	"sclogit_q0.9999_f0.3_p1": r"$x_0=18.89$, $a=4.168$",
	"sclogit_q0.9999_f0.003_p1": r"$x_0=18.89$, $a=0.0417$",
	"sclogit_q0.9999_f0.01_p1": r"$x_0=18.89$, $a=0.139$",
	"sclogit_q0.9999_f0.03_p1": r"$x_0=18.89$, $a=0.417$",
	"sclogit_q0.9999_f0.1_p1": r"$x_0=18.89$, $a=1.389$",
	"sclogit_q0.9999_f0.3_p1": r"$x_0=18.89$, $a=4.168$",
	"sclogit_q0.9999_f1_p1": r"$x_0=18.89$, $a=13.89$",
	"am_q0.5_f0.3_p1": r"$x_0=0.0005$, $a=0.028$ (on $A$)",
	"am_q0.9_f0.3_p1": r"$x_0=0.0462$, $a=0.028$ (on $A$)",
	"am_q0.99_f0.3_p1": r"$x_0=0.0769$, $a=0.028$ (on $A$)",
	"am_q0.999_f0.3_p1": r"$x_0=0.0937$, $a=0.028$ (on $A$)",
	"am_q0.9995_f0.3_p1": r"$x_0=0.0995$, $a=0.028$ (on $A$)",
	"am_q0.9999_f0.3_p1": r"$x_0=0.1121$, $a=0.028$ (on $A$)",
	"am_q0.9999_f0.003_p1": r"$x_0=0.1121$, $a=0.00028$ (on $A$)",
	"am_q0.9999_f0.01_p1": r"$x_0=0.1121$, $a=0.00093$ (on $A$)",
	"am_q0.9999_f0.03_p1": r"$x_0=0.1121$, $a=0.0028$ (on $A$)",
	"am_q0.9999_f0.1_p1": r"$x_0=0.1121$, $a=0.0093$ (on $A$)",
	"am_q0.9999_f0.3_p1": r"$x_0=0.1121$, $a=0.028$ (on $A$)",
	"am_q0.9999_f1_p1": r"$x_0=0.1121$, $a=0.0932$ (on $A$)",
	"U_deadband": r"$\sum_{i\leq j}[\frac{1}{k}\log(1+e^{k(\sqrt{\delta^2+\eta^2}-\eta-\tau)})]^2$, $\delta=\Delta\log A$, $\tau=q_{0.999}$, $k=3$, $\eta=0.01$",
	"g_logrev": r"$g(U_{am})=\exp(0.1216-0.4698\ln U_{am}+0.0660\ln^2 U_{am})$, in A",
}


def formula_for(col):
	if col in FORMULAS:
		return FORMULAS[col]
	if col.startswith("sigref_"):
		return r"$\sum_{i\leq j}|\sigma(\frac{A-x_0}{a})-\sigma(\frac{A^{r}-x_0}{a})|^{2}$"
	if col.startswith("sclogit_"):
		pw = col.rsplit("_p", 1)[-1]
		return (r"$\sum_{ik}|\sigma(\frac{\tilde Z-x_0}{a})-"
			r"\sigma(\frac{\tilde Z^{r}-x_0}{a})|^{" + pw + r"}$")
	if col.startswith("sig_"):
		return r"$\sum_{i\leq j}\sigma(\frac{A_{ij}-x_0}{a})$  (no reference)"
	if col.split("_")[0] in DSPACES:
		return (r"$\sum [\frac{1}{k}\log(1+e^{k(\sqrt{\delta+\eta^2}-\eta-\tau)})]^2$"
			"  (deadband)")
	return ""


def cmd_scatter(args):
	"""The energy against the decode RMSD, by group: the plot that says whether an energy is
	usable, because the typicality numbers are a summary of exactly this picture."""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from scipy.stats import spearmanr
	d, _ = _load(args)
	for extra in [x for x in args.extra_scores.split(",") if x]:
		import pandas as pd
		e = pd.read_csv(os.path.join(HERE, extra), low_memory=False)
		new = [c for c in e.columns if c not in d.columns or c == "frame_id"]
		d = d.merge(e[new], on="frame_id", how="left")
	cols = args.y.split(",")
	col = {"natural": "#d97757", "random": "#b0a9a0", "sampled": "#2d6a8e",
		"reference": "#000000"}
	if args.xmax:
		# drop the frames outright rather than clipping the axis, so each panel's y range is
		# set by the points that remain
		d = d[d[args.x] <= args.xmax]
		print(f"{len(d)} frames with {args.x} <= {args.xmax}")
	if args.only_common:
		d = d.dropna(subset=cols + [args.x])
		print(f"{len(d)} frames carry every energy plotted")
	nc = args.ncols if args.ncols > 0 else len(cols)
	nr = -(-len(cols) // nc)
	fig, axg = plt.subplots(nr, nc, figsize=(4.0 * nc, 3.8 * nr), squeeze=False)
	ax = [a for row in axg for a in row]
	for a in ax[len(cols):]:
		a.axis("off")
	for k, y in enumerate(cols):
		for g, sub in d.groupby("group"):
			ok = sub.dropna(subset=[args.x, y])
			ax[k].scatter(ok[args.x], ok[y], s=9, alpha=0.7, linewidths=0,
				color=col.get(g, "#555555"), label=g if k == 0 else None)
		s_ = d[d.group == "sampled"].dropna(subset=[args.x, y])
		n_ = d[d.group == "natural"].dropna(subset=[args.x, y])
		if args.logy:
			# symlog where an energy goes negative (the Potts terms do)
			ax[k].set_yscale("log" if (d[y].dropna() > 0).all() else "symlog")
		if args.logx:
			ax[k].set_xscale("log")
		ax[k].set_xlabel(f"{args.x} (A)", fontsize=9)
		ax[k].set_ylabel(y.replace("_", " "), fontsize=9)
		ax[k].set_title(f"$\\rho$ {spearmanr(s_[args.x], s_[y]).statistic:+.3f} sampled; "
			f"naturals {len(n_)}", fontsize=9)
		ax[k].tick_params(labelsize=8)
	ax[0].legend(fontsize=8, markerscale=2)
	fig.suptitle(args.title or "energy against the decode deviation, by group", fontsize=11)
	fig.tight_layout(h_pad=2.2)
	if args.formulas:
		lines = [f"{y.replace('_', ' ')}:  {formula_for(y)}" for y in cols if formula_for(y)]
		fig.subplots_adjust(bottom=0.06 + 0.016 * len(lines))
		fig.text(0.02, 0.012 + 0.016 * (len(lines) - 1), "\n".join(lines), fontsize=8,
			va="top", ha="left", linespacing=1.9)
	out = os.path.join(HERE, args.out)
	fig.savefig(out, dpi=170, bbox_inches="tight")
	plt.close(fig)
	print("wrote", out)


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)

	m = sub.add_parser("score", help="GPU: the (x0, a) grid on both objects")
	m.add_argument("--ref", default="pten_1d5r")
	m.add_argument("--frames", default="energy_rmsd/forms_frames.tsv")
	m.add_argument("--spaces", default=",".join(SPACES + DSPACES))
	m.add_argument("--q-grid", default="",
		help="comma-separated reference quantiles for x0; empty uses the standard grid. Use "
			"this to refine around a point, e.g. 0.9995,0.9999,0.99995,0.99999,0.999999")
	m.add_argument("--a-frac", default="",
		help="comma-separated widths, as fractions of the reference's q(0.999) - q(0.5)")
	m.add_argument("--calib", type=int, default=12,
		help="frames used to calibrate the deadband's tau on the deviations")
	m.add_argument("--n", type=int, default=0, help="subsample; 0 for all")
	m.add_argument("--seed", type=int, default=0)
	m.add_argument("--out", default="energy_rmsd/sigref_scores.csv")
	m.set_defaults(fn=cmd_score)

	f = sub.add_parser("fit", help="CPU: rank every grid point under each criterion")
	f.add_argument("--scores", default="energy_rmsd/sigref_scores.csv")
	f.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
	f.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
	f.add_argument("--out-table", default="energy_rmsd/sigref_table.csv")
	f.set_defaults(fn=cmd_fit)

	p = sub.add_parser("plot", help="CPU: the criteria over the grid")
	p.add_argument("--out-table", default="energy_rmsd/sigref_table.csv")
	p.add_argument("--title", default="")
	p.add_argument("--out", default="../docs/figures/sigref_grid.png")
	p.set_defaults(fn=cmd_plot)

	c = sub.add_parser("scatter", help="CPU: chosen energies against the decode RMSD, by group")
	c.add_argument("--scores", default="energy_rmsd/sigref_scores.csv")
	c.add_argument("--y", default="U_am,sclogit_q0.9999_f0.1_p1")
	c.add_argument("--x", default="rmsd_ref")
	c.add_argument("--logy", action="store_true", default=True)
	c.add_argument("--no-logy", dest="logy", action="store_false")
	c.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
	c.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
	c.add_argument("--extra-scores", default="",
		help="comma-separated score csvs to merge in by frame_id, e.g. "
			"energy_rmsd/dist_scores.csv for Zambon's U_cm and FoC")
	c.add_argument("--xmax", type=float, default=0.0,
		help="keep only frames with x at or below this, and rescale every panel to them")
	c.add_argument("--logx", action="store_true", default=True)
	c.add_argument("--no-logx", dest="logx", action="store_false")
	c.add_argument("--formulas", action="store_true",
		help="print each energy's functional form in a block under the panels")
	c.add_argument("--ncols", type=int, default=0, help="wrap the panels after this many")
	c.add_argument("--only-common", action="store_true",
		help="keep only the frames present in every energy plotted")
	c.add_argument("--title", default="")
	c.add_argument("--out", default="../docs/figures/sigref_scatter.png")
	c.set_defaults(fn=cmd_scatter)

	args = ap.parse_args()
	args.fn(args)


if __name__ == "__main__":
	main()
