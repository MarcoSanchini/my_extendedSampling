"""
U = U_am + lambda * E_potts: choosing lambda, and testing the combination before buying GPU time.

The case for the combination (2026-12-15). U_am is right about WHERE to mutate -- the sites it
picks have the same mean RSA and family entropy as the sites evolution picks -- and wrong about
HOW MUCH: it is a squared distance from one sequence, so its measure is a single basin and the
natural homologues sit at the 99.7-100th percentile of its own ensemble at matched Hd. The
Potts energy is the complement: fitted to the family, no reference sequence in it, and its
couplings carry the coevolution U_am provably does not (they predict the reference decode's
contacts at AUC 0.76, where U_am's own per-pair contributions give 0.42-0.51). So the
hypothesis is that U_am chooses the positions and the Potts term chooses the residues.

WHAT THIS SCRIPT DOES, all on the CPU, from frames that are already scored:
  scale   the only non-arbitrary way to set lambda without a run: both terms grow roughly
          linearly in the Hamming distance, so the slopes dU/dHd fix the lambda at which one
          substitution costs as much in the Potts term as in U_am. That is the lambda at which
          the two terms compete on equal footing per move, and it is the centre of the grid.
  scan    for a grid of lambda: the typicality percentile of the natural homologues, the
          partial Spearman with the decode RMSD given Hd, and the separation of naturals from
          random mutants. Each is computed on the frames as they are.
  reweight  the same ensemble quantities, but importance-reweighted to the combined energy,
          exp(-lambda E_potts / T), with the effective sample size printed beside every number.
          This is the honest version: it estimates what the NEW ensemble would look like, and
          it is trustworthy only while the ESS stays a decent fraction of the frame count.

WHAT IT CANNOT DO. A static scan cannot tell you the acceptance rate or the mixing of the
combined energy, and the reweighting dies long before the interesting lambda if the two
ensembles do not overlap. Both are reasons to run the short chain the scan recommends, not
substitutes for it:

  python -u run_nsites.py --ref pten_1d5r --T <T> --moves 5000 \\
      --lambda-am 1.0 --lambda-potts <lambda> \\
      --potts-model energy_rmsd/potts_heldout.npz --out pten1d5r_study/potts_pilot/T<T>

Usage
  python -u uam_potts.py scale
  python -u uam_potts.py scan
  python -u uam_potts.py reweight --T 4
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.abspath(os.path.join(HERE, "..", "code"))
for _p in (HERE, CODE_DIR, os.path.join(CODE_DIR, "tests")):
	if _p not in sys.path:
		sys.path.insert(0, _p)


def load(args):
	"""The frames, their U_am, their Potts energy and their decode RMSD, in one table."""
	import pandas as pd
	import potts
	d = pd.read_csv(os.path.join(HERE, args.frames), sep="\t", dtype={"T": str})
	d = d.rename(columns={"spacing": "group", "U": "U_am"})
	z = np.load(os.path.join(HERE, args.model), allow_pickle=True)
	d["U_potts"], d["E_field"], d["E_coupling"] = potts.energy(
		d.seq.tolist(), z["h"].astype(np.float64), z["J"].astype(np.float64))
	# the decode RMSD, where it was measured
	import energy_forms as ef
	s = ef.load_joined(args.frames_glob, args.scores_glob)[
		["frame_id", "rmsd_ref", "rmsd_xtal", "U_am"]].rename(columns={"U_am": "U_am_scored"})
	d = d.merge(s, on="frame_id", how="left")
	bad = d.U_am.isna() | (d.U_am == 0)
	d.loc[bad, "U_am"] = d.loc[bad, "U_am_scored"]
	d.loc[d.frame_id == "reference", "U_am"] = 0.0
	return d


def _slope(x, y):
	"""Least squares slope through the origin-free fit, used for dU/dHd."""
	A = np.c_[np.ones_like(x), x]
	return float(np.linalg.lstsq(A, y, rcond=None)[0][1])


def cmd_scale(args):
	d = load(args)
	s = d[d.group == "sampled"]
	for name, sub in (("all sampled", s), ("folded, Hd <= 160", s[s.Hd <= 160])):
		a = _slope(sub.Hd.to_numpy(float), sub.U_am.to_numpy(float))
		b = _slope(sub.Hd.to_numpy(float), sub.U_potts.to_numpy(float))
		c = _slope(sub.Hd.to_numpy(float), sub.E_coupling.to_numpy(float))
		print(f"{name}: dU_am/dHd {a:9.2f}   dE_potts/dHd {b:8.3f}   "
			f"(coupling part {c:8.3f})   -> lambda* {a / b:8.2f}")
	print("\nlambda* is where one substitution costs the same in both terms. Below it the "
		"Potts term only tilts U_am's choice of residue; above it the Potts term chooses and "
		"U_am tilts. Scan both sides.")


def _percentile_at_matched_hd(d, col, group, window=10, min_n=20):
	s = d[d.group == "sampled"]
	out = []
	for _, r in d[d.group == group].iterrows():
		near = s[np.abs(s.Hd - r.Hd) <= window]
		if len(near) >= min_n:
			out.append(100.0 * (near[col] < r[col]).mean())
	return float(np.mean(out)) if out else np.nan


def _partial_spearman(x, y, z):
	from scipy.stats import rankdata, pearsonr
	rx, ry, rz = (rankdata(v) for v in (x, y, z))
	A = np.c_[np.ones_like(rz), rz]
	res = lambda a: a - A @ np.linalg.lstsq(A, a, rcond=None)[0]  # noqa: E731
	return float(pearsonr(res(rx), res(ry)).statistic)


def _auc_matched(d, col, window=10):
	"""Natural homologues against random mutants of the same Hd: does the energy prefer the
	real ones? U_am does only above Hd ~80, where random mutants stop folding."""
	nat, rnd = d[d.group == "natural"], d[d.group == "random"]
	wins = tot = 0
	for _, a in nat.iterrows():
		m = rnd[np.abs(rnd.Hd - a.Hd) <= window]
		wins += float((m[col] > a[col]).sum()) + 0.5 * float((m[col] == a[col]).sum())
		tot += len(m)
	return wins / tot if tot else np.nan


def cmd_scan(args):
	import pandas as pd
	d = load(args)
	lam = [0.0] + [float(x) for x in np.geomspace(args.lam_min, args.lam_max, args.n_lam)]
	rows = []
	print(f"{'lambda':>9s} {'nat pct':>8s} {'rnd pct':>8s} {'AUC nat/rnd':>12s} "
		f"{'partial|Hd':>11s} {'potts share':>12s}")
	for L in lam:
		d["U"] = d.U_am + L * d.U_potts
		s = d[(d.group == "sampled") & d.rmsd_ref.notna()]
		share = (L * d.U_potts.abs()).mean() / (d.U_am.abs().mean() + (L * d.U_potts.abs()).mean())
		row = dict(lam=L,
			nat_pct=_percentile_at_matched_hd(d, "U", "natural"),
			rnd_pct=_percentile_at_matched_hd(d, "U", "random"),
			auc=_auc_matched(d, "U"),
			partial=_partial_spearman(s.U.to_numpy(), s.rmsd_ref.to_numpy(), s.Hd.to_numpy()),
			share=share)
		rows.append(row)
		print(f"{L:9.3g} {row['nat_pct']:8.1f} {row['rnd_pct']:8.1f} {row['auc']:12.3f} "
			f"{row['partial']:11.3f} {share:12.3f}")
	pd.DataFrame(rows).to_csv(os.path.join(HERE, args.out), index=False)
	print(f"\nwrote {args.out}")
	print("nat pct: where the natural homologues sit in the sampled ensemble at matched Hd. "
		"50 is the target, 100 is U_am's failure (they are impossible), 0 is the opposite "
		"failure (the ensemble is nowhere near them).\nAUC: naturals against random mutants "
		"of the same Hd, 1.0 means the energy always prefers the real one.\nThe scan scores "
		"frames SAMPLED WITH U_am, so it says which energy ranks them better, not what the "
		"new ensemble looks like -- that is `reweight`, and finally a short chain.")


def cmd_reweight(args):
	"""What the ensemble at one temperature would become, by importance reweighting."""
	d = load(args)
	s = d[(d.group == "sampled") & (d["T"].astype(str) == str(args.T))].copy()
	if len(s) < 20:
		raise SystemExit(f"only {len(s)} sampled frames at T={args.T}")
	# matched Hd, as everywhere else: only the homologues whose distance the frames of this
	# temperature actually reach, or the percentile compares sequences at different Hd.
	nat = d[(d.group == "natural") & (np.abs(d.Hd - s.Hd.mean()) <= args.hd_window)]
	print(f"T = {args.T}: {len(s)} frames, <U_am> {s.U_am.mean():.0f}, "
		f"<Hd> {s.Hd.mean():.0f}, <E_potts> {s.U_potts.mean():.0f}")
	print(f"{len(nat)} natural homologues within {args.hd_window} of <Hd>")
	print(f"\n{'lambda':>9s} {'ESS':>7s} {'<Hd>':>7s} {'<U_am>':>9s} {'<E_potts>':>10s} "
		f"{'nat pct':>8s}")
	for L in [0.0] + [float(x) for x in np.geomspace(args.lam_min, args.lam_max, args.n_lam)]:
		w = np.exp(-(L * s.U_potts.to_numpy() - L * s.U_potts.to_numpy().min()) / float(args.T))
		w = w / w.sum()
		ess = 1.0 / (w ** 2).sum()
		hd = float(w @ s.Hd.to_numpy())
		ua = float(w @ s.U_am.to_numpy())
		ep = float(w @ s.U_potts.to_numpy())
		u = s.U_am.to_numpy() + L * s.U_potts.to_numpy()
		pct = np.nan
		if len(nat):
			un = nat.U_am.to_numpy() + L * nat.U_potts.to_numpy()
			near = [100.0 * float((w * (u < x)).sum()) for x in un]
			pct = float(np.mean(near))
		print(f"{L:9.3g} {ess:7.1f} {hd:7.1f} {ua:9.0f} {ep:10.0f} {pct:8.1f}")
	print("\nESS is the effective number of frames behind each row: once it falls below about "
		"a tenth of the frame count the row is one frame's opinion, and the only way on is a "
		"chain.")


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)
	for name, fn, help_ in (("scale", cmd_scale, "the lambda at which one mutation costs the same in both"),
			("scan", cmd_scan, "the criteria over a lambda grid"),
			("reweight", cmd_reweight, "the reweighted ensemble at one temperature")):
		p = sub.add_parser(name, help=help_)
		p.add_argument("--frames", default="energy_rmsd/forms_frames.tsv")
		p.add_argument("--model", default="energy_rmsd/potts_heldout.npz")
		p.add_argument("--frames-glob", default="energy_rmsd/*_frames.tsv")
		p.add_argument("--scores-glob", default="energy_rmsd/*_scores.csv")
		p.add_argument("--lam-min", type=float, default=0.03)
		p.add_argument("--lam-max", type=float, default=30.0)
		p.add_argument("--n-lam", type=int, default=10)
		p.add_argument("--out", default="energy_rmsd/uam_potts_scan.csv")
		if name == "reweight":
			p.add_argument("--T", default="4")
			p.add_argument("--hd-window", type=int, default=25)
		p.set_defaults(fn=fn)
	args = ap.parse_args()
	args.fn(args)


if __name__ == "__main__":
	main()
