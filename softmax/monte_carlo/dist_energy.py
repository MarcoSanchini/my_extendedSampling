"""
U_D = sum_{i<j} (D_ij - D_ij^ref)^2, the structure logits read as a geometry rather than a
classification.

WHY (Marco, 2026-12-16). U_structure_ce takes the same logits and reads them as a
cross-entropy over VQ structure tokens. Measured on the 324x19 scan it beats U_am per site
and on all three variant AUCs, and loses per substitution --- a token cross-entropy asks how
disturbed the local geometry is, so two substitutions that disturb it similarly earn a
similar penalty whatever the residues are. A quadratic form on the predicted DISTANCE MAP
asks a different question, one with a metric in it: not "is this the same token" but "is this
pair the same distance apart".

Three properties it has that the November contact-map energy did not:
  - no threshold, so no soft/hard contact question;
  - no generate(), so no sampling schedule and no stochasticity -- the structure tokens are
    the ARGMAX of one forward pass, exactly as the sampler already takes the reference's;
  - differentiable IN PRINCIPLE but not yet here. The argmax is the only non-differentiable
    step, and removing it is one line inside the decoder: `x = self.embed(structure_tokens)`
    becomes `x = p @ self.embed.weight` with p the token probabilities. That is the version
    that could enter the sampler, and it is the next step if these numbers are worth it.
    This script scores with the argmax, which is what the sampler already uses to define the
    reference's structure tokens.

THE ONE TRAP, stated before any plot. If D and the RMSD come from the same decode, then
U_D and the RMSD are two norms of the same displacement and their correlation is close to a
tautology: sum (D - D_ref)^2 IS the squared dRMSD, which bounds and is bounded by the
coordinate RMSD. That plot measures how tight that algebraic relation is, nothing more. The
informative plot is U_D against an INDEPENDENT measurement of the deviation, and we have one:
the two-step generate() decode already scored in energy_rmsd/*_scores.csv. `plot` draws both,
side by side, and labels which is which.

Subcommands
  score  GPU, astaroth. For each frame: one structure-logits forward, argmax (or soft)
         tokens, the structure decoder, then the CA distance map, U_D in three weightings,
         the dRMSD, and the RMSD of this decode to the reference's own and to the crystal.
  plot   CPU. U_D against the same-decode RMSD and against the independent generate() RMSD,
         coloured by temperature, with the naturals and the random mutants marked.

Usage
  nohup python -u dist_energy.py score --ref pten_1d5r \\
      --frames energy_rmsd/forms_frames.tsv --out energy_rmsd/dist_scores.csv \\
      > dist_energy.log 2>&1 &
  python -u dist_energy.py plot --scores energy_rmsd/dist_scores.csv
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
	from utils.energies import compute_U_dist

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

	def coords(seq):
		"""One forward for the structure logits, then the decoder: deterministic, no
		generate(), no schedule."""
		ep = ExtendedProtein(sequence=seq, requires_grad=False, device=device)
		ep.expand()
		with torch.no_grad():
			lg = model.predict_structure_logits(sequence_probs=ep.get_probs())
			tok = lg[1:-1].argmax(-1)
			toks = torch.cat([torch.tensor([bos], device=device), tok,
				torch.tensor([eos], device=device)]).unsqueeze(0)
			dec = decoder.decode(toks)
		bb = dec["bb_pred"][0, 1:-1, :3].float().cpu().numpy()
		pl = dec["plddt"][0, 1:-1].float().cpu().numpy() if "plddt" in dec else np.full(L, np.nan)
		pl = pl * 100 if np.nanmax(pl) <= 1 else pl
		return bb, pl

	ref_bb, ref_pl = coords(ref)
	ca_ref = ref_bb[:, 1]
	D_ref = torch.cdist(torch.tensor(ca_ref)[None], torch.tensor(ca_ref)[None])[0]
	print(f"# {args.ref}, L={L}; reference decode mean pLDDT {np.nanmean(ref_pl):.1f}, "
		f"RMSD to crystal {rmsd_tm(ca_ref[paired], bb_x[paired, 1])[0]:.2f} A", flush=True)
	# the two weightings, fixed by the reference's own geometry
	w_inv = 1.0 / (1.0 + D_ref)
	w_cont = (D_ref < args.ca_cutoff).float()

	rows = []
	for n, fr in enumerate(frames.itertuples(index=False)):
		bb, pl = coords(fr.seq)
		ca = bb[:, 1]
		D = torch.cdist(torch.tensor(ca)[None], torch.tensor(ca)[None])[0]
		npair = L * (L - 1) / 2
		rows.append(dict(frame_id=fr.frame_id, label=fr.label, T=fr.T, group=fr.spacing,
			Hd=int(fr.Hd), U_am_logged=float(fr.U),
			U_D=float(compute_U_dist(D, D_ref)),
			U_D_inv=float(compute_U_dist(D, D_ref, w_inv)),
			U_D_contacts=float(compute_U_dist(D, D_ref, w_cont)),
			dRMSD=float(np.sqrt(float(compute_U_dist(D, D_ref)) / npair)),
			rmsd_argmax_ref=float(rmsd_tm(ca, ca_ref)[0]),
			rmsd_argmax_xtal=float(rmsd_tm(ca[paired], bb_x[paired, 1])[0]),
			plddt=float(np.nanmean(pl))))
		if (n + 1) % 25 == 0:
			print(f"  {n + 1}/{len(frames)}", flush=True)
	out = pd.DataFrame(rows)
	out.to_csv(os.path.join(HERE, args.out), index=False)
	print(f"wrote {args.out} ({len(out)} rows)")
	print(out[["U_D", "U_D_inv", "U_D_contacts", "dRMSD", "rmsd_argmax_ref",
		"rmsd_argmax_xtal", "plddt"]].describe().T.to_string())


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
	fig.suptitle("The distance-matrix energy against three measurements of the deviation",
		fontsize=11, y=1.02)
	fig.tight_layout()
	out = os.path.join(HERE, args.out)
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	fig.savefig(out, dpi=175, bbox_inches="tight")
	plt.close(fig)
	print("wrote", out)
	for y in ("U_D", "U_D_inv", "U_D_contacts", "U_am"):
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
	m.add_argument("--exp", default="structure_compare/1D5R.pdb")
	m.add_argument("--pair-csv", default="structure_compare/pten_1d5r_vs_1D5R_per_residue.csv")
	m.add_argument("--out", default="energy_rmsd/dist_scores.csv")
	m.set_defaults(fn=cmd_score)

	q = sub.add_parser("plot", help="CPU: U_D against the deviation, three ways")
	q.add_argument("--scores", default="energy_rmsd/dist_scores.csv")
	q.add_argument("--y", default="U_D")
	q.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
	q.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
	q.add_argument("--out", default="../docs/figures/dist_energy.png")
	q.set_defaults(fn=cmd_plot)

	args = ap.parse_args()
	args.fn(args)


if __name__ == "__main__":
	main()
