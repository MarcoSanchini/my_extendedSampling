"""
A bank of candidate energies, scored on the same frames, judged on the same criteria.

WHY THIS EXISTS (2026-12-15). The supervisor proposes replacing the squared difference of
logarithms in U_am with a generalised sigmoid of the attention itself,

    U = sum_ij sigma((A_ij - x0) / a),

and fitting (x0, a) so that U is linear in the decode RMSD. Two remarks belong next to that
proposal before any fitting:

  1. LINEARITY IS ALREADY FREE. U = g(U_am) with g the direct fit r(U_am) is, by construction,
     an energy in angstroms that is linear in r on average (monte_carlo/fit_r_of_uam.py,
     docs/energy_in_angstroms.tex). Any monotone reparametrisation linearises the mean
     relation, and none of them changes a single acceptance ratio's ORDERING. What a new
     functional FORM can buy that a reparametrisation cannot is a TIGHTER relation -- less
     spread in r at fixed U -- and a better ensemble. So the criteria here are not linearity.
     They are, in order:
        (a) partial Spearman of U with r GIVEN the Hamming distance. U_am's raw +0.80 is
            mostly Hd; given Hd it is +0.11 against the crystal, +0.33 against the reference
            decode. That residual is the structural signal, and it is what has to grow.
        (b) the typicality test: natural homologues must not be outliers of the energy's own
            ensemble at matched Hd. U_am puts them at the 99.7-100th percentile, which is the
            defect that matters, and no choice of parameters fixes it for a squared distance
            from one sequence.
        (c) spread of r at fixed U, which is what an energy in angstroms actually promises.
  2. THE SIGMOID FORM DEPENDS ON THE MAP ONLY THROUGH THE HISTOGRAM OF ITS ENTRIES. Two maps
     with the same histogram and different structure have the same energy. It is also a soft
     count of entries above x0 at fixed total mass (the rows of A are normalised: measured row
     sums 0.989 +- 0.134, total 320.4 of L = 324), so it measures how CONCENTRATED the map is.
     That is a real quantity and it is reference-free -- the property U_am lacks -- but it has
     no fold specificity: any sharply determined structure concentrates the map.

Because the supervisor's form is a function of the histogram alone, this script stores a 1D
log-histogram of A per frame (1 KB) in the GPU pass, and then every (x0, a) is re-evaluated on
the CPU for free, exactly, with no second GPU pass. The reference-anchored forms are computed
on a grid of (x0, a) in the same pass.

Subcommands
  prepare   CPU. A stratified subsample of the already scored frames -- every temperature, the
            natural homologues, and the random mutants as a held-out control -- into one tsv.
  score     GPU, astaroth. One forward pass per frame gives the attention map; a second gives
            the sequence logits for the pseudo-likelihood (--no-pll to skip). Writes the bank
            of scalars plus the histograms.
  fit       CPU. Re-evaluates the supervisor's form on a dense (x0, a) grid from the stored
            histograms and reports the best parameters under each criterion.
  evaluate  CPU. Every energy in the bank against criteria (a), (b), (c), side by side with
            U_am and with the Potts / pseudo-likelihood terms.

Usage
  python -u energy_forms.py prepare --out energy_rmsd/forms_frames.tsv
  nohup python -u energy_forms.py score --ref pten_1d5r --frames energy_rmsd/forms_frames.tsv \
      --out energy_rmsd/forms_scores.csv > forms_score.log 2>&1 &
  python -u energy_forms.py fit --scores energy_rmsd/forms_scores.csv
  python -u energy_forms.py evaluate --scores energy_rmsd/forms_scores.csv
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.abspath(os.path.join(HERE, "..", "code"))
CUSTOMS_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "customs"))
for _p in (HERE, CODE_DIR, CUSTOMS_DIR, os.path.join(CODE_DIR, "tests")):
	if _p not in sys.path:
		sys.path.insert(0, _p)

FRAME_COLS = ["frame_id", "label", "T", "chain", "move", "U", "Hd", "tau_U", "spacing", "seq"]

# The histogram the sigmoid forms are re-evaluated from. Log-spaced because A spans six
# decades (median 5e-4, 99.99th percentile 0.11) and the threshold of interest sits in the
# upper two. 400 bins over six decades is a bin ratio of 1.035, well inside the sharpest
# sigmoid worth fitting (a = x0/5 has a width of 20%).
HIST_LO, HIST_HI, HIST_N = 1e-7, 1.0, 400

# The (x0, a) grid the reference-anchored forms are computed on in the GPU pass. The
# reference-free form needs no grid: it comes out of the histogram afterwards.
X0_GRID = (0.002, 0.005, 0.01, 0.02, 0.05)
A_FRAC = (0.2, 0.5, 1.0)

DROP = ("logquad", "curve", "forms")
# logquad: its U_am column is the MAPPED energy in angstroms, not U_am. curve / forms: this
# script's and contact_maps.py's own output.


# --------------------------------------------------------------------------- prepare
def _keep(path, drop):
	b = os.path.basename(path)
	return not any(b.startswith(x) for x in drop)


def load_joined(frames_glob, scores_glob, drop=DROP):
	"""Every frame that has both a sequence and a scored U_am."""
	import pandas as pd
	frames = []
	for p in [x for x in sorted(glob.glob(os.path.join(HERE, frames_glob))) if _keep(x, drop)]:
		try:
			d = pd.read_csv(p, sep="\t", dtype={"T": str})
		except Exception as e:  # noqa: BLE001
			print(f"  skipped {os.path.basename(p)}: {e}")
			continue
		if "seq" not in d.columns or "frame_id" not in d.columns:
			continue
		d["source"] = os.path.basename(p).replace("_frames.tsv", "")
		frames.append(d[["frame_id", "label", "T", "seq", "source"]])
	scores = []
	for p in [x for x in sorted(glob.glob(os.path.join(HERE, scores_glob))) if _keep(x, drop)]:
		d = pd.read_csv(p, dtype={"T": str}, low_memory=False)
		if not {"frame_id", "U_am"} <= set(d.columns):
			continue
		keep = [c for c in ("frame_id", "U_am", "rmsd_xtal", "rmsd_ref", "plddt", "Hd")
			if c in d.columns]
		scores.append(d[keep])
	if not frames or not scores:
		raise SystemExit("no frames or no scores found; run from softmax/monte_carlo")
	f = pd.concat(frames, ignore_index=True).drop_duplicates("frame_id")
	s = pd.concat(scores, ignore_index=True).drop_duplicates("frame_id")
	d = f.merge(s, on="frame_id", how="inner")
	print(f"{len(f)} frames with sequences, {len(s)} scored, {len(d)} with both")
	return d


def _group(row):
	"""sampled / natural / random -- the three populations every criterion needs apart."""
	src = str(row["source"])
	if src.startswith("natural"):
		return "natural"
	if "random" in src or src.startswith("controls") or src.startswith("block"):
		return "random"
	return "sampled"


def cmd_prepare(args):
	import pandas as pd
	from references import get_reference
	_, ref = get_reference(args.ref)
	d = load_joined(args.frames_glob, args.scores_glob)
	d = d[d.seq.str.len() == len(ref)]
	d = d[d.frame_id != "reference"]
	d["group"] = d.apply(_group, axis=1)
	rng = np.random.default_rng(args.seed)
	rows = [dict(frame_id="reference", label="reference", T="-", chain="reference", move=0,
		U=0.0, Hd=0, tau_U=np.nan, spacing="reference", seq=ref)]
	print(f"\n{'group':>9s} {'T':>7s} {'have':>6s} {'take':>5s}  U_am range")
	for (g, T), sub in d.groupby(["group", "T"], sort=True):
		n = min(args.per_group if g == "sampled" else args.per_control, len(sub))
		take = sub.iloc[rng.choice(len(sub), n, replace=False)]
		print(f"{g:>9s} {str(T):>7s} {len(sub):6d} {n:5d}  "
			f"{sub.U_am.min():.0f} to {sub.U_am.max():.0f}")
		for _, r in take.iterrows():
			rows.append(dict(frame_id=r.frame_id, label=f"{g}:T{T}", T=T,
				chain=str(r.get("label", "-")), move=0, U=float(r.U_am),
				Hd=int(r.get("Hd", -1)), tau_U=np.nan, spacing=g, seq=r.seq))
	out = pd.DataFrame(rows)[FRAME_COLS]
	path = os.path.join(HERE, args.out)
	os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
	out.to_csv(path, sep="\t", index=False)
	print(f"\nwrote {args.out}: {len(out)} sequences ({out.seq.nunique()} distinct), "
		f"{(out.spacing == 'sampled').sum()} sampled / {(out.spacing == 'natural').sum()} "
		f"natural / {(out.spacing == 'random').sum()} random.\nNext, on astaroth:\n"
		f"  nohup python -u energy_forms.py score --ref {args.ref} --frames {args.out} "
		f"--out energy_rmsd/forms_scores.csv > forms_score.log 2>&1 &")


# --------------------------------------------------------------------------- score
def cmd_score(args):
	import pandas as pd
	import torch
	from references import get_reference
	from classes.rate_sampler import ExtendedProteinRateSampler
	from classes.ExtendedProtein import ExtendedProtein
	from utils.energies import (compute_U_am, compute_U_masked, compute_U_pll, compute_U_rowkl,
		compute_U_sigmoid, compute_U_sigmoid_ref, compute_U_sqdiff)

	_, ref = get_reference(args.ref)
	L = len(ref)
	frames = pd.read_csv(os.path.join(HERE, args.frames), sep="\t", dtype={"T": str})
	if (frames.seq.str.len() != L).any():
		raise SystemExit(f"{args.frames} holds sequences that are not {L} long: wrong --ref?")
	device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
	if device.type != "cuda":
		raise SystemExit("no GPU: run this on astaroth.")

	sampler = ExtendedProteinRateSampler(config_settings={})
	sampler.model.to(device)
	model = sampler.model

	mask = None
	if args.ref_cmap:
		z = np.load(os.path.join(HERE, args.ref_cmap), allow_pickle=True)
		mask = torch.as_tensor(z["cmap_ref"].astype(np.float32), device=device)
		print(f"contact mask from {args.ref_cmap}: {int(mask.sum())} pairs")

	def probs_tokens(seq):
		ep = ExtendedProtein(sequence=seq, requires_grad=False, device=device)
		ep.expand()
		return ep.get_probs(), ep.tokens

	edges = torch.logspace(np.log10(HIST_LO), np.log10(HIST_HI), HIST_N + 1, device=device)
	iu = torch.triu_indices(L, L, offset=0, device=device)

	with torch.no_grad():
		p_ref, _ = probs_tokens(ref)
		am_ref = model.predict_attention(sequence_probs=p_ref).float()

	rows, hists = [], []
	grid = [(x0, x0 * f) for x0 in X0_GRID for f in A_FRAC]
	for n, fr in enumerate(frames.itertuples(index=False)):
		with torch.no_grad():
			p, tok = probs_tokens(fr.seq)
			am = model.predict_attention(sequence_probs=p).float()
			rec = dict(frame_id=fr.frame_id, label=fr.label, T=fr.T, group=fr.spacing,
				Hd=int(fr.Hd), U_logged=float(fr.U))
			rec["U_am"] = float(compute_U_am(am, am_ref))
			rec["U_sqdiff"] = float(compute_U_sqdiff(am, am_ref))
			rec["U_rowkl"] = float(compute_U_rowkl(am, am_ref))
			if mask is not None:
				rec["U_contacts"] = float(compute_U_masked(am, am_ref, mask))
			# reference-free concentration measures, for the same price
			v = am[iu[0], iu[1]]
			rec["mass"] = float(am.sum())
			rec["sum_sq"] = float((v ** 2).sum())
			rec["max_A"] = float(v.max())
			rows_p = am / am.sum(-1, keepdim=True).clamp_min(1e-12)
			rec["row_entropy"] = float(-(rows_p * torch.log(rows_p + 1e-12)).sum(-1).mean())
			for x0, a in grid:
				k = f"{x0:g}_{a:g}"
				rec[f"sig_{k}"] = float(compute_U_sigmoid(am, x0, a))
				rec[f"sigref_{k}"] = float(compute_U_sigmoid_ref(am, am_ref, x0, a))
			if not args.no_pll:
				lg = model.predict_sequence_logits(sequence_probs=p)
				rec["U_pll"] = float(compute_U_pll(lg[1:-1], tok[1:-1]))
			rows.append(rec)
			# bucketize gives 0 below HIST_LO, i for [edges[i-1], edges[i]), N+1 above HIST_HI,
			# which is exactly the indexing cmd_fit's `centres` assumes.
			hists.append(torch.bucketize(v, edges).bincount(minlength=HIST_N + 2)
				[:HIST_N + 2].cpu().numpy().astype(np.int32))
		if (n + 1) % 25 == 0:
			print(f"  {n + 1}/{len(frames)}", flush=True)

	out = pd.DataFrame(rows)
	path = os.path.join(HERE, args.out)
	out.to_csv(path, index=False)
	np.savez_compressed(path.replace(".csv", "_hist.npz"),
		frame_id=np.array([r["frame_id"] for r in rows]), hist=np.stack(hists), edges=edges.cpu().numpy())
	print(f"wrote {args.out} ({len(out)} rows) and its _hist.npz")
	print(out.describe().T.to_string())


# --------------------------------------------------------------------------- fit / evaluate
def _partial_spearman(x, y, z):
	"""Spearman of x and y with z (the Hamming distance) partialled out, on ranks."""
	from scipy.stats import rankdata, pearsonr
	rx, ry, rz = (rankdata(v) for v in (x, y, z))
	def resid(a):
		A = np.c_[np.ones_like(rz), rz]
		return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
	return float(pearsonr(resid(rx), resid(ry)).statistic)


def _typicality(d, col):
	"""The standing acceptance test: where the natural homologues sit inside the SAMPLED
	ensemble at matched Hd. A good energy puts them in the body, not at the top."""
	s = d[d.group == "sampled"]
	nat = d[d.group == "natural"]
	if not len(nat) or not len(s):
		return np.nan
	pct = []
	for _, r in nat.iterrows():
		near = s[np.abs(s.Hd - r.Hd) <= 10]
		if len(near) >= 20:
			pct.append(100.0 * (near[col] < r[col]).mean())
	return float(np.mean(pct)) if pct else np.nan


def _sigmoid_from_hist(hist, centres, x0, a):
	"""The supervisor's form, re-evaluated exactly from the stored histogram."""
	return hist @ (1.0 / (1.0 + np.exp(-(centres - x0) / a)))


def _load_eval(args):
	import pandas as pd
	d = pd.read_csv(os.path.join(HERE, args.scores))
	ref = load_joined(args.frames_glob, args.scores_glob)[
		["frame_id", "rmsd_xtal", "rmsd_ref", "plddt"]]
	d = d.merge(ref, on="frame_id", how="left")
	return d


def cmd_fit(args):
	from scipy.stats import spearmanr
	d = _load_eval(args)
	z = np.load(os.path.join(HERE, args.scores.replace(".csv", "_hist.npz")), allow_pickle=True)
	order = {f: i for i, f in enumerate(z["frame_id"])}
	keep = d.frame_id.isin(order).to_numpy()
	d = d[keep].reset_index(drop=True)
	H = z["hist"][[order[f] for f in d.frame_id]]
	edges = z["edges"]
	centres = np.r_[0.0, np.sqrt(edges[:-1] * edges[1:]), edges[-1]]
	H = H[:, :len(centres)].astype(np.float64)
	s = d.group == "sampled"
	r = d.rmsd_ref.to_numpy()
	hd = d.Hd.to_numpy()
	print(f"{len(d)} frames with histograms, {int(s.sum())} sampled\n")
	print(f"{'x0':>8s} {'a':>8s} {'rho(r)':>8s} {'partial|Hd':>11s} {'R2 linear':>10s} "
		f"{'rel.range':>10s}")
	best = []
	for x0 in np.geomspace(5e-4, 0.1, 25):
		for f in (0.1, 0.2, 0.5, 1.0):
			U = _sigmoid_from_hist(H, centres, x0, x0 * f)
			if np.std(U[s.to_numpy()]) == 0:
				continue
			rho = spearmanr(U[s.to_numpy()], r[s.to_numpy()]).statistic
			par = _partial_spearman(U[s.to_numpy()], r[s.to_numpy()], hd[s.to_numpy()])
			A = np.c_[np.ones(int(s.sum())), U[s.to_numpy()]]
			pred = A @ np.linalg.lstsq(A, r[s.to_numpy()], rcond=None)[0]
			ss = 1 - ((r[s.to_numpy()] - pred) ** 2).sum() / (
				(r[s.to_numpy()] - r[s.to_numpy()].mean()) ** 2).sum()
			rel = (U.max() - U.min()) / abs(U.mean())
			best.append((abs(par), x0, x0 * f, rho, par, ss, rel))
	best.sort(reverse=True)
	for _, x0, a, rho, par, ss, rel in best[:15]:
		print(f"{x0:8.4f} {a:8.4f} {rho:8.3f} {par:11.3f} {ss:10.3f} {rel:10.4f}")
	print("\nthe criterion is |partial given Hd|; U_am's own value is printed by `evaluate`")


def cmd_evaluate(args):
	from scipy.stats import spearmanr
	d = _load_eval(args)
	cols = [c for c in d.columns if c.startswith(("U_", "sig", "sum_", "row_", "max_", "mass"))]
	s = d[d.group == "sampled"]
	print(f"{len(d)} frames: " + ", ".join(f"{g} {int((d.group == g).sum())}"
		for g in d.group.unique()))
	print(f"\n{'energy':>18s} {'rho(r_ref)':>10s} {'rho(r_xtal)':>11s} {'partial|Hd':>11s} "
		f"{'R2 lin':>7s} {'nat pct':>8s}")
	out = []
	for c in cols:
		v = s[c].to_numpy()
		if not np.isfinite(v).all() or np.std(v) == 0:
			continue
		rr = spearmanr(v, s.rmsd_ref).statistic
		rx = spearmanr(v, s.rmsd_xtal).statistic
		par = _partial_spearman(v, s.rmsd_ref.to_numpy(), s.Hd.to_numpy())
		A = np.c_[np.ones(len(v)), v]
		pred = A @ np.linalg.lstsq(A, s.rmsd_ref.to_numpy(), rcond=None)[0]
		ss = 1 - ((s.rmsd_ref - pred) ** 2).sum() / ((s.rmsd_ref - s.rmsd_ref.mean()) ** 2).sum()
		typ = _typicality(d, c)
		out.append((abs(par), c, rr, rx, par, ss, typ))
		print(f"{c:>18s} {rr:10.3f} {rx:11.3f} {par:11.3f} {ss:7.3f} {typ:8.1f}")
	print("\nnat pct = where the natural homologues sit in the sampled ensemble at matched Hd "
		"(50 is typical, 100 is an outlier at the top). U_am scores 99.7-100.")
	import pandas as pd
	pd.DataFrame(out, columns=["abs_partial", "energy", "rho_ref", "rho_xtal", "partial_Hd",
		"r2_linear", "nat_pct"]).sort_values("abs_partial", ascending=False).to_csv(
		os.path.join(HERE, args.out_table), index=False)
	print(f"wrote {args.out_table}")


def _auc_matched(d, col, window=10):
	"""Natural homologues against random mutants of the same Hd."""
	nat, rnd = d[d.group == "natural"], d[d.group == "random"]
	wins = tot = 0
	for _, a in nat.iterrows():
		m = rnd[np.abs(rnd.Hd - a.Hd) <= window]
		wins += float((m[col] > a[col]).sum()) + 0.5 * float((m[col] == a[col]).sum())
		tot += len(m)
	return wins / tot if tot else np.nan


def cmd_plot(args):
	"""The supervisor's sigmoid, in four panels: where the threshold sits in the map's own
	histogram, the energy against the decode RMSD, and how the two criteria move with x0."""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from scipy.stats import spearmanr

	d = _load_eval(args)
	z = np.load(os.path.join(HERE, args.scores.replace(".csv", "_hist.npz")), allow_pickle=True)
	order = {f: i for i, f in enumerate(z["frame_id"])}
	d = d[d.frame_id.isin(order)].reset_index(drop=True)
	H = z["hist"][[order[f] for f in d.frame_id]].astype(np.float64)
	edges = z["edges"]
	centres = np.r_[0.0, np.sqrt(edges[:-1] * edges[1:]), edges[-1]]
	H = H[:, :len(centres)]
	# the energy is -sum sigma(.): above the turnover it FALLS with the deviation
	def U_of(x0, a):
		return -_sigmoid_from_hist(H, centres, x0, a)

	col = {"sampled": "#1f4e79", "natural": "#c2622d", "random": "#8a8a8a"}
	fig, ax = plt.subplots(1, 4, figsize=(17.5, 4.0))

	# 1. where the threshold sits
	iref = int(np.argmax(d.frame_id == "reference")) if (d.frame_id == "reference").any() else 0
	h = H[iref]
	m = centres > 0
	ax[0].step(centres[m], h[m] / h[m].sum(), where="mid", color="#333333", lw=1.0,
		label="entries of $A$ (reference)")
	ax[0].set_xscale("log"); ax[0].set_yscale("log")
	ax[0].set_xlabel("$A_{ij}$", fontsize=9)
	ax[0].set_ylabel("fraction of pairs", fontsize=9)
	tw = ax[0].twinx()
	xs = np.geomspace(1e-5, 1.0, 400)
	for x0, a, c in ((args.x0, args.a, "#c2622d"), (0.005, 0.0025, "#7a9cc6")):
		tw.plot(xs, 1 / (1 + np.exp(-(xs - x0) / a)), color=c, lw=1.6,
			label=f"$x_0$={x0:g}, $a$={a:g}")
	tw.set_ylabel("$\\sigma((A-x_0)/a)$", fontsize=9)
	tw.legend(fontsize=7, loc="upper left")
	ax[0].set_title("the threshold against the map's own histogram", fontsize=9)

	# 2. the energy against the deviation
	d["U"] = U_of(args.x0, args.a)
	d["U"] = d.U - d.U.min() + 1.0
	for g, sub in d.groupby("group"):
		ok = sub.dropna(subset=["rmsd_ref"])
		ax[1].scatter(ok.rmsd_ref, ok.U, s=7, alpha=0.6, linewidths=0,
			color=col.get(g, "#555555"), label=g)
	sm = d[(d.group == "sampled")].dropna(subset=["rmsd_ref"])
	ax[1].set_xscale("log"); ax[1].set_yscale("log")
	ax[1].set_xlabel("RMSD of the decode to the reference's (A)", fontsize=9)
	ax[1].set_ylabel("$-U_\\sigma$, shifted", fontsize=9)
	ax[1].set_title(f"$x_0$={args.x0:g}, $a$={args.a:g}: $\\rho$ = "
		f"{spearmanr(sm.rmsd_ref, sm.U).statistic:+.3f} on sampled frames", fontsize=9)
	ax[1].legend(fontsize=7, markerscale=2)

	# 3 and 4. how the criteria move with the threshold
	x0s = np.geomspace(5e-4, 0.1, 22)
	for a_frac, c in ((0.1, "#1f4e79"), (0.5, "#c2622d"), (1.0, "#8a8a8a")):
		par, typ, auc = [], [], []
		for x0 in x0s:
			d["U"] = U_of(x0, x0 * a_frac)
			sm = d[(d.group == "sampled")].dropna(subset=["rmsd_ref"])
			par.append(_partial_spearman(sm.U.to_numpy(), sm.rmsd_ref.to_numpy(),
				sm.Hd.to_numpy()))
			typ.append(_typicality(d, "U"))
			auc.append(_auc_matched(d, "U"))
		ax[2].plot(x0s, par, color=c, lw=1.4, label=f"$a = {a_frac:g}\\,x_0$")
		ax[3].plot(x0s, typ, color=c, lw=1.4, label=f"typicality, $a={a_frac:g}x_0$")
		ax[3].plot(x0s, 100 * np.array(auc), color=c, lw=1.0, ls="--")
	for k, lab in ((2, "partial $\\rho$ with RMSD given $H_d$"), (3, "percentile / AUC x 100")):
		ax[k].set_xscale("log"); ax[k].set_xlabel("$x_0$", fontsize=9)
		ax[k].set_ylabel(lab, fontsize=9)
		ax[k].legend(fontsize=7)
	ax[2].axhline(args.uam_partial, color="#000000", lw=0.9, ls=":")
	ax[2].text(5.5e-4, args.uam_partial + 0.02, f"$U_{{am}}$ = {args.uam_partial:.2f}",
		fontsize=7)
	ax[2].set_title("the structural signal", fontsize=9)
	ax[3].axhline(50, color="#000000", lw=0.9, ls=":")
	ax[3].set_title("solid: homologues' percentile (50 = typical)\ndashed: AUC against random "
		"mutants, x100", fontsize=9)
	for a in ax:
		a.tick_params(labelsize=8)
	fig.suptitle("The reference-free sigmoid energy $U_\\sigma = \\sum_{ij} "
		"\\sigma((A_{ij}-x_0)/a)$, read with the sign that makes it rise with the deviation",
		fontsize=11, y=1.03)
	fig.tight_layout()
	out = os.path.join(HERE, args.out)
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	fig.savefig(out, dpi=170, bbox_inches="tight")
	plt.close(fig)
	print("wrote", out)


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)

	p = sub.add_parser("prepare", help="CPU: stratified subsample of the scored frames")
	p.add_argument("--ref", default="pten_1d5r")
	p.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
	p.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
	p.add_argument("--per-group", type=int, default=60, help="sampled frames per temperature")
	p.add_argument("--per-control", type=int, default=150, help="naturals / randoms per group")
	p.add_argument("--seed", type=int, default=0)
	p.add_argument("--out", default="energy_rmsd/forms_frames.tsv")
	p.set_defaults(fn=cmd_prepare)

	m = sub.add_parser("score", help="GPU: the whole bank, one forward pass per frame")
	m.add_argument("--ref", default="pten_1d5r")
	m.add_argument("--frames", default="energy_rmsd/forms_frames.tsv")
	m.add_argument("--ref-cmap", default="energy_rmsd/curve_maps.npz",
		help="npz holding cmap_ref, for the contact-masked U_am; '' to skip")
	m.add_argument("--no-pll", action="store_true", help="skip the pseudo-likelihood pass")
	m.add_argument("--out", default="energy_rmsd/forms_scores.csv")
	m.set_defaults(fn=cmd_score)

	q = sub.add_parser("fit", help="CPU: the supervisor's (x0, a), from the histograms")
	q.add_argument("--scores", default="energy_rmsd/forms_scores.csv")
	q.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
	q.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
	q.set_defaults(fn=cmd_fit)

	g = sub.add_parser("plot", help="CPU: the sigmoid energy, four panels")
	g.add_argument("--scores", default="energy_rmsd/forms_scores.csv")
	g.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
	g.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
	g.add_argument("--x0", type=float, default=0.0414)
	g.add_argument("--a", type=float, default=0.0041)
	g.add_argument("--uam-partial", type=float, default=0.580)
	g.add_argument("--out", default="../docs/figures/sigmoid_energy.png")
	g.set_defaults(fn=cmd_plot)

	e = sub.add_parser("evaluate", help="CPU: every energy against every criterion")
	e.add_argument("--scores", default="energy_rmsd/forms_scores.csv")
	e.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
	e.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
	e.add_argument("--out-table", default="energy_rmsd/forms_table.csv")
	e.set_defaults(fn=cmd_evaluate)

	args = ap.parse_args()
	args.fn(args)


if __name__ == "__main__":
	main()
