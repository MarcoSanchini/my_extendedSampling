"""
One figure: what random sequences add. Spearman rho(U_am, RMSD) inside Hamming-distance bins for the
sampled frames alone (all T pooled, past equilibration) and for the sampled frames plus random
sequences (380 random controls: N-point mutants N = 10-324, uniform random, shuffled; and the hot
sweep's random-start chains). Grey ticks at the bottom mark where random sequences sit.

  cd softmax/monte_carlo
  python -u plot_rho_vs_hd_random.py --bin 20 --target rmsd_xtal --hot pten1d5r_study/hot/scores_1dec.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uam_vs_rmsd as u  # noqa: E402


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--ladder", default=os.path.join(HERE, "energy_rmsd", "scores.csv"))
	ap.add_argument("--hot", default=os.path.join(HERE, "pten1d5r_study", "hot", "scores.csv"))
	ap.add_argument("--controls", default=os.path.join(HERE, "energy_rmsd", "controls_scores.csv"))
	ap.add_argument("--extra", nargs="*", default=None)
	ap.add_argument("--target", default="rmsd_xtal", choices=list(u.TARGETS))
	ap.add_argument("--bin", type=int, default=20)
	ap.add_argument("--min-n", type=int, default=20)
	ap.add_argument("--n-boot", type=int, default=300)
	ap.add_argument("--seed", type=int, default=0)
	ap.add_argument("--out", default=None)
	ap.add_argument("--matched", default=os.path.join(HERE, "energy_rmsd", "matched_random_scores.csv"),
		help="random mutants drawn uniformly inside every Hd bin (matched_random_frames.tsv, scored on the GPU). "
			"When present, each bin mixes EQUAL numbers of sampled and random sequences.")
	a = ap.parse_args()
	if a.extra is None:
		a.extra = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in ("extra_scores.csv", "extra2_scores.csv"))
			if os.path.isfile(x)]
	out = a.out or os.path.join(HERE, "energy_rmsd", "uam_vs_rmsd", f"rho_vs_hd_random_{a.target}.png")
	rng = np.random.default_rng(a.seed)
	samp, rnd, ctrl = u.load(a)
	edges = u.hd_bins(a.bin)
	balanced = os.path.isfile(a.matched)
	if balanced:
		# Equal numbers per bin: k = min(sampled, random) of EACH, so random sequences are half of
		# every bin instead of a handful at a few mutation levels.
		m = pd.read_csv(a.matched)
		m = m[m.frame_id != "reference"].copy()
		m["T"], m["tau_U"], m["spacing"], m["branch"], m["cls"] = np.nan, 1.0, 1.0, "control", "control"
		bs, br = np.digitize(samp.Hd, edges) - 1, np.digitize(m.Hd, edges) - 1
		ks, kr = [], []
		for b in range(len(edges) - 1):
			i_s, i_r = samp.index[bs == b].to_numpy(), m.index[br == b].to_numpy()
			k = min(len(i_s), len(i_r))
			if k:
				ks.extend(rng.choice(i_s, k, replace=False))
				kr.extend(rng.choice(i_r, k, replace=False))
		samp, rand = samp.loc[ks], m.loc[kr]
		print(f"balanced: {len(samp)} sampled + {len(rand)} random, equal per bin")
	else:
		print("NOTE: no matched random set yet; using the old controls (unbalanced, few Hd levels)")
		rand = pd.concat([ctrl, rnd], ignore_index=True)
	every = pd.concat([samp, rand], ignore_index=True)
	t = a.target
	plt = u.setup()
	fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
	for df, col, name in ((samp, "#1a1a1a", "sampled only"), (every, u.CONTROL, "sampled + random")):
		b = u.per_bin(df, t, edges, a.min_n, a.n_boot, rng)
		x, y = u.gapped(b, "rho", a.bin)
		_, lo = u.gapped(b, "ci_lo", a.bin)
		_, hi = u.gapped(b, "ci_hi", a.bin)
		ax.fill_between(x, lo, hi, color=col, alpha=.12, lw=0)
		ax.plot(x, y, "-o", ms=4, lw=1.6, color=col,
			label=f"{name}: pooled rho {u.spearman(df.U_am, df[t]):+.2f}, given Hd {u.partial_spearman(df.U_am, df[t], df.Hd):+.2f}")
		print(f"\n{name}\n" + b[["lo_edge", "hi_edge", "n", "rho", "ci_lo", "ci_hi"]].round(3).to_string(index=False))
	ax.plot(rand.Hd, np.full(len(rand), -0.57), "|", color=u.CONTROL, ms=6, alpha=.3)
	ax.text(2, -0.53, "Hd of each random sequence", fontsize=6.5, color=u.MUTED)
	ax.axhline(0, color=u.MUTED, lw=.6)
	ax.set_ylim(-.6, 1.02)
	ax.set_xlim(0, 324)
	ax.set_xlabel("Hamming distance to the reference")
	ax.set_ylabel(f"Spearman rho(U_am, {t})")
	ax.set_title(f"Effect of random sequences: rho(U_am, {u.TARGETS[t]}) in Hd bins of width {a.bin}\n" +
		("EQUAL numbers of sampled and random per bin; " if balanced else "UNBALANCED (old controls); ")
		+ f"sampled n = {len(samp)} (all T), random n = {len(rand)}; bins with >= {a.min_n} frames; band = 95% CI",
		loc="left", fontsize=8)
	ax.legend(loc="upper left", fontsize=7)
	fig.savefig(out, dpi=200)
	print(f"\nSaved -> {out}")


if __name__ == "__main__":
	main()
