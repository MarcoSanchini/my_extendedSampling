"""
A quadratic form on the STRUCTURE LOGITS, and a quadratic form on the distance map they decode
to.

WHY (Marco, 2026-12-16). U_structure_ce takes ESM3's structure logits and reads them as a
cross-entropy over VQ structure tokens. Measured on the 324x19 scan it beats U_am per site and
on all three variant AUCs and loses per substitution --- a token cross-entropy asks how
disturbed the local geometry is, so two substitutions that disturb it similarly earn a similar
penalty whatever the residues are. The proposal here is to keep the same object and change the
functional form to the one U_am uses, a squared difference from the reference, element by
element over the [L, 4096] logit matrix:

    U_slogit = sum_{i,k} (Z_ik - Z_ik^ref)^2 .

It needs one forward pass, no decoder, no threshold, no generate(), and it is DIFFERENTIABLE,
which the decoded coordinates are not.

THE GAUGE, which has to be settled before any number means anything. A softmax is invariant
under adding a constant to a whole row of logits, so two matrices predicting identical
structure distributions can differ by an arbitrary per-position offset and the raw form
charges for it. Three readings are computed side by side (utils.energies.compute_U_slogit):
`raw` as written, `centred` with each row's mean removed, and `logprob`, the squared
difference of log-probabilities, which is gauge-fixed by construction and is exactly U_am's
form on another object. If raw and centred differ much, the gauge was carrying the signal.

Alongside, for the price of one decoder pass, the geometric version U_D = sum_{i<j}
(D_ij - D_ij^ref)^2 on the CA distance map of the argmax decode. It is not differentiable and
is not a candidate energy; it is here because it is the structure the logits actually mean,
and because it gives an RMSD for every frame. `--no-decode` skips it.

THE TRAP IN THE PLOT. If a distance map and an RMSD come from the same decode they are two
norms of one displacement and their correlation is near-algebraic. `plot` therefore draws
three panels -- the same decode, labelled as the tautology check; the independent two-step
generate() decode already in energy_rmsd/*_scores.csv; and the crystal -- and only the last
two are evidence. The logit energies are measured against the same three.

Subcommands
  score  GPU, astaroth. Per frame: the three logit energies, and unless --no-decode the three
         distance energies, the dRMSD and two RMSDs.
  plot   CPU. Any of them against the three deviations, with the naturals and random mutants
         marked, and a table of every energy against every deviation.

Usage
  nohup python -u dist_energy.py score --ref pten_1d5r \\
      --frames energy_rmsd/forms_frames.tsv --out energy_rmsd/dist_scores.csv \\
      > dist_energy.log 2>&1 &
  python -u dist_energy.py plot --scores energy_rmsd/dist_scores.csv --y U_slogit_centred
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


def subsample(frames, n, seed=0, min_control=75):
	"""n frames spread evenly over the temperatures and groups already in the tsv."""
	if n <= 0 or n >= len(frames):
		return frames
	rng = np.random.default_rng(seed)
	keys = frames.groupby(["spacing", "T"], sort=True).indices
	per = max(1, n // max(len(keys), 1))
	take = []
	for (group, _), idx in keys.items():
		# the naturals and the random mutants are one group each, not one per temperature,
		# so an even split would leave a handful of them; they are controls and need a floor.
		k = max(per, min_control) if group in ("natural", "random") else per
		take.extend(rng.choice(idx, min(k, len(idx)), replace=False))
	take = sorted(set(take))
	return frames.iloc[take].reset_index(drop=True)


def cmd_score(args):
	import pandas as pd
	import torch
	from references import get_reference
	from energy_vs_rmsd import read_crystal_backbone, rmsd_tm
	from classes.rate_sampler import ExtendedProteinRateSampler
	from classes.ExtendedProtein import ExtendedProtein
	from utils.energies import compute_U_cm, compute_U_dist, compute_U_slogit, compute_FoC

	_, ref = get_reference(args.ref)
	L = len(ref)
	frames = pd.read_csv(os.path.join(HERE, args.frames), sep="\t", dtype={"T": str})
	if (frames.seq.str.len() != L).any():
		raise SystemExit(f"{args.frames} holds sequences that are not {L} long: wrong --ref?")
	if "spacing" not in frames.columns:
		frames["spacing"] = "sampled"
	frames = subsample(frames, args.n, args.seed)
	print(f"{len(frames)} frames, argmax structure tokens from one forward pass")
	device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
	if device.type != "cuda":
		raise SystemExit("no GPU: run this on astaroth.")

	sampler = ExtendedProteinRateSampler(config_settings={})
	sampler.model.to(device)
	model = sampler.model
	decoder = model.get_structure_decoder()
	bos = decoder.special_tokens["BOS"]
	eos = decoder.special_tokens["EOS"]
	bb_x = read_crystal_backbone(os.path.join(HERE, args.exp),
		os.path.join(HERE, args.pair_csv), L)
	paired = np.isfinite(bb_x).all((1, 2))

	def one_pass(seq):
		"""One forward for the structure logits -- which is the whole of the logit energy --
		and, unless --no-decode, the decoder on their argmax, which is deterministic: no
		generate(), no schedule."""
		ep = ExtendedProtein(sequence=seq, requires_grad=False, device=device)
		ep.expand()
		with torch.no_grad():
			lg = model.predict_structure_logits(sequence_probs=ep.get_probs())[1:-1].float()
			if args.no_decode:
				return lg, None, None
			tok = lg.argmax(-1)
			toks = torch.cat([torch.tensor([bos], device=device), tok,
				torch.tensor([eos], device=device)]).unsqueeze(0)
			dec = decoder.decode(toks)
		bb = dec["bb_pred"][0, 1:-1, :3].float().cpu().numpy()
		pl = dec["plddt"][0, 1:-1].float().cpu().numpy() if "plddt" in dec else np.full(L, np.nan)
		pl = pl * 100 if np.nanmax(pl) <= 1 else pl
		return lg, bb, pl

	lg_ref, ref_bb, ref_pl = one_pass(ref)
	print(f"# {args.ref}, L={L}; structure logits {tuple(lg_ref.shape)}", flush=True)
	if ref_bb is not None:
		ca_ref = ref_bb[:, 1]
		D_ref = torch.cdist(torch.tensor(ca_ref)[None], torch.tensor(ca_ref)[None])[0]
		# the two weightings, fixed by the reference's own geometry
		w_inv = 1.0 / (1.0 + D_ref)
		w_cont = (D_ref < args.ca_cutoff).float()
		cm_ref = w_cont
		print(f"#   argmax decode: mean pLDDT {np.nanmean(ref_pl):.1f}, RMSD to crystal "
			f"{rmsd_tm(ca_ref[paired], bb_x[paired, 1])[0]:.2f} A", flush=True)

	rows = []
	for n, fr in enumerate(frames.itertuples(index=False)):
		lg, bb, pl = one_pass(fr.seq)
		rec = dict(frame_id=fr.frame_id, label=fr.label, T=fr.T, group=fr.spacing,
			Hd=int(fr.Hd), U_am_logged=float(fr.U))
		# the energy itself: the squared difference of the structure logits, element by
		# element, in its three gauges
		for mode in ("raw", "centred", "logprob"):
			rec[f"U_slogit_{mode}"] = float(compute_U_slogit(lg, lg_ref, mode))
		if bb is not None:
			ca = bb[:, 1]
			D = torch.cdist(torch.tensor(ca)[None], torch.tensor(ca)[None])[0]
			# Zambon 2024's own energy, the squared difference of CONTACT MAPS, on the same
			# argmax decode. It is what the differentiable candidates are standing in for, so
			# how well each tracks it is the thesis's own question.
			cm = (D < args.ca_cutoff).float()
			rec.update(U_cm=float(compute_U_cm(cm, cm_ref)),
				FoC=float(compute_FoC(cm, cm_ref)))
			npair = L * (L - 1) / 2
			rec.update(U_D=float(compute_U_dist(D, D_ref)),
				U_D_inv=float(compute_U_dist(D, D_ref, w_inv)),
				U_D_contacts=float(compute_U_dist(D, D_ref, w_cont)),
				dRMSD=float(np.sqrt(float(compute_U_dist(D, D_ref)) / npair)),
				rmsd_argmax_ref=float(rmsd_tm(ca, ca_ref)[0]),
				rmsd_argmax_xtal=float(rmsd_tm(ca[paired], bb_x[paired, 1])[0]),
				plddt=float(np.nanmean(pl)))
		rows.append(rec)
		if (n + 1) % 25 == 0:
			print(f"  {n + 1}/{len(frames)}", flush=True)
	out = pd.DataFrame(rows)
	out.to_csv(os.path.join(HERE, args.out), index=False)
	print(f"wrote {args.out} ({len(out)} rows)")
	cols = [c for c in ("U_slogit_raw", "U_slogit_centred", "U_slogit_logprob", "U_cm", "FoC",
		"U_D",
		"U_D_inv", "U_D_contacts", "dRMSD", "rmsd_argmax_ref", "rmsd_argmax_xtal", "plddt")
		if c in out.columns]
	print(out[cols].describe().T.to_string())


def cmd_plot(args):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import pandas as pd
	from scipy.stats import spearmanr
	import energy_forms as ef

	d = pd.read_csv(os.path.join(HERE, args.scores))
	s = ef.load_joined(args.frames_glob, args.scores_glob)[
		["frame_id", "rmsd_ref", "rmsd_xtal", "U_am"]]
	d = d.merge(s, on="frame_id", how="left", suffixes=("", "_gen"))
	col = {"sampled": "#1f4e79", "natural": "#c2622d", "random": "#8a8a8a"}
	fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
	pairs = [("rmsd_argmax_ref", "same decode (tautology check)"),
		("rmsd_ref", "generate() decode, independent"),
		("rmsd_xtal", "crystal 1D5R")]
	for k, (x, title) in enumerate(pairs):
		if x not in d.columns:
			continue
		for g, sub in d.groupby("group"):
			ax[k].scatter(sub[x], sub[args.y], s=7, alpha=0.6, linewidths=0,
				color=col.get(g, "#555555"), label=g)
		ok = d[[x, args.y]].dropna()
		sm = d[(d.group == "sampled")][[x, args.y]].dropna()
		rho = spearmanr(ok[x], ok[args.y]).statistic
		rho_s = spearmanr(sm[x], sm[args.y]).statistic if len(sm) > 5 else np.nan
		ax[k].set_xscale("log"); ax[k].set_yscale("log")
		ax[k].set_xlabel(f"RMSD to the {title} (A)", fontsize=9)
		ax[k].set_title(f"$\\rho$ = {rho:+.3f} all, {rho_s:+.3f} sampled", fontsize=9)
		ax[k].tick_params(labelsize=8)
	ax[0].set_ylabel(f"${args.y}$", fontsize=10)
	ax[0].legend(fontsize=8, markerscale=2)
	fig.suptitle(f"${args.y}$ against three measurements of the deviation", fontsize=11,
		y=1.02)
	fig.tight_layout()
	out = os.path.join(HERE, args.out)
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	fig.savefig(out, dpi=175, bbox_inches="tight")
	plt.close(fig)
	print("wrote", out)
	for y in ("U_slogit_raw", "U_slogit_centred", "U_slogit_logprob", "U_cm", "U_D", "U_D_inv",
			"U_D_contacts", "U_am"):
		if y not in d.columns:
			continue
		sm = d[d.group == "sampled"]
		line = [f"{y:>14s}"]
		for x, _ in pairs:
			if x in d.columns:
				ok = sm[[x, y]].dropna()
				line.append(f"{spearmanr(ok[x], ok[y]).statistic:+7.3f}" if len(ok) > 5
					else "      -")
		print(" ".join(line))
	print(f"{'':>14s} " + " ".join(f"{t.split(' ')[0]:>7s}" for _, t in pairs))
	if "U_cm" in d.columns:
		sm = d[d.group == "sampled"]
		print("\nAgainst Zambon's own energy (the squared difference of contact maps on the "
			"same decode),\nwhich is what a differentiable energy is standing in for:")
		for y in ("U_slogit_raw", "U_slogit_centred", "U_slogit_logprob", "U_D", "U_am"):
			if y in sm.columns:
				ok = sm[["U_cm", y]].dropna()
				if len(ok) > 5:
					print(f"  {y:>18s}  rho = {spearmanr(ok.U_cm, ok[y]).statistic:+.3f}")


def cmd_grid(args):
	if getattr(args, "linear", False):
		args.logx = args.logy = False
	"""One panel per energy, all against the same measurement of the deviation."""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import pandas as pd
	from scipy.stats import spearmanr
	import energy_forms as ef

	d = pd.read_csv(os.path.join(HERE, args.scores))
	s = ef.load_joined(args.frames_glob, args.scores_glob)[
		["frame_id", "rmsd_ref", "rmsd_xtal", "U_am"]]
	d = d.merge(s, on="frame_id", how="left", suffixes=("", "_gen"))
	cols = [c for c in args.y.split(",") if c in d.columns]
	if not cols:
		raise SystemExit(f"none of {args.y} is a column of {args.scores}")
	col = {"sampled": "#1f4e79", "natural": "#c2622d", "random": "#8a8a8a"}
	fig, ax = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 4.2), squeeze=False)
	ax = ax[0]
	for k, y in enumerate(cols):
		for g, sub in d.groupby("group"):
			ok = sub.dropna(subset=[args.x, y])
			ok = ok[ok[y] > 0] if args.logy else ok
			ax[k].scatter(ok[args.x], ok[y], s=8, alpha=0.65, linewidths=0,
				color=col.get(g, "#555555"), label=g if k == 0 else None)
		sm = d[d.group == "sampled"].dropna(subset=[args.x, y])
		al = d.dropna(subset=[args.x, y])
		if args.logx:
			ax[k].set_xscale("log")
		if args.logy:
			ax[k].set_yscale("log")
		ax[k].set_xlabel(f"{args.x} (A)", fontsize=9)
		ax[k].set_ylabel(y.replace("_", " "), fontsize=10)
		ax[k].set_title(f"$\\rho$ = {spearmanr(sm[args.x], sm[y]).statistic:+.3f} sampled, "
			f"{spearmanr(al[args.x], al[y]).statistic:+.3f} all", fontsize=9)
		ax[k].tick_params(labelsize=8)
	ax[0].legend(fontsize=8, markerscale=2)
	fig.suptitle(args.title or f"against {args.x}", fontsize=11, y=1.02)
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

	m = sub.add_parser("score", help="GPU: decode from the argmax logits and compare distances")
	m.add_argument("--ref", default="pten_1d5r")
	m.add_argument("--frames", default="energy_rmsd/forms_frames.tsv")
	m.add_argument("--n", type=int, default=600, help="subsample size; 0 for all")
	m.add_argument("--seed", type=int, default=0)
	m.add_argument("--ca-cutoff", type=float, default=8.0)
	m.add_argument("--no-decode", action="store_true",
		help="the logit energy only: skip the decoder, and with it every RMSD measured here")
	m.add_argument("--exp", default="structure_compare/1D5R.pdb")
	m.add_argument("--pair-csv", default="structure_compare/pten_1d5r_vs_1D5R_per_residue.csv")
	m.add_argument("--out", default="energy_rmsd/dist_scores.csv")
	m.set_defaults(fn=cmd_score)

	q = sub.add_parser("plot", help="CPU: U_D against the deviation, three ways")
	q.add_argument("--scores", default="energy_rmsd/dist_scores.csv")
	q.add_argument("--y", default="U_slogit_centred")
	q.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
	q.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
	q.add_argument("--out", default="../docs/figures/dist_energy.png")
	q.set_defaults(fn=cmd_plot)

	g = sub.add_parser("grid", help="CPU: one panel per energy, against one deviation")
	g.add_argument("--scores", default="energy_rmsd/dist_scores.csv")
	g.add_argument("--y", default="U_slogit_raw,U_slogit_centred,U_slogit_logprob,U_am")
	g.add_argument("--x", default="rmsd_ref",
		help="rmsd_ref (the independent generate() decode), rmsd_xtal, or rmsd_argmax_ref")
	g.add_argument("--logy", action="store_true", default=True)
	g.add_argument("--no-logy", dest="logy", action="store_false")
	g.add_argument("--logx", action="store_true", default=True)
	g.add_argument("--no-logx", dest="logx", action="store_false")
	g.add_argument("--linear", action="store_true",
		help="natural scale on both axes (shorthand for --no-logx --no-logy)")
	g.add_argument("--title", default="")
	g.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
	g.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
	g.add_argument("--out", default="../docs/figures/slogit_vs_rmsd.png")
	g.set_defaults(fn=cmd_grid)

	args = ap.parse_args()
	args.fn(args)


if __name__ == "__main__":
	main()
