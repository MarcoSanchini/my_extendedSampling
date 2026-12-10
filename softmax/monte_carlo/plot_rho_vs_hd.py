"""
One figure: Spearman rho(U_am, RMSD) inside Hamming-distance bins, every sampled temperature pooled
(only frames past equilibration; no random controls). Two lines: RMSD to the 1D5R crystal and RMSD to
the reference's own decode, each with its 95% block-bootstrap interval.

  cd softmax/monte_carlo
  python -u plot_rho_vs_hd.py --bin 20 --hot pten1d5r_study/hot/scores_1dec.csv
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uam_vs_rmsd as u  # noqa: E402


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--ladder", default=os.path.join(HERE, "energy_rmsd", "scores.csv"))
	ap.add_argument("--hot", default=os.path.join(HERE, "pten1d5r_study", "hot", "scores.csv"))
	ap.add_argument("--controls", default=os.path.join(HERE, "energy_rmsd", "controls_scores.csv"))
	ap.add_argument("--extra", nargs="*", default=None)
	ap.add_argument("--bin", type=int, default=20)
	ap.add_argument("--min-n", type=int, default=30)
	ap.add_argument("--n-boot", type=int, default=300)
	ap.add_argument("--seed", type=int, default=0)
	ap.add_argument("--out", default=os.path.join(HERE, "energy_rmsd", "uam_vs_rmsd", "rho_vs_hd_simple.png"))
	a = ap.parse_args()
	if a.extra is None:
		a.extra = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in ("extra_scores.csv", "extra2_scores.csv", "extra3_scores.csv"))
			if os.path.isfile(x)]
	rng = np.random.default_rng(a.seed)
	samp, _, _ = u.load(a)
	edges = u.hd_bins(a.bin)
	plt = u.setup()
	fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
	for t, col, name in (("rmsd_xtal", "#1a1a1a", "RMSD to 1D5R crystal"),
			("rmsd_ref", "#2563eb", "RMSD to reference's own decode")):
		b = u.per_bin(samp, t, edges, a.min_n, a.n_boot, rng)
		x, y = u.gapped(b, "rho", a.bin)
		_, lo = u.gapped(b, "ci_lo", a.bin)
		_, hi = u.gapped(b, "ci_hi", a.bin)
		ax.fill_between(x, lo, hi, color=col, alpha=.12, lw=0)
		ax.plot(x, y, "-o", ms=4, lw=1.6, color=col, label=f"{name} (pooled rho {u.spearman(samp.U_am, samp[t]):+.2f})")
		print(f"\n{t}\n" + b[["lo_edge", "hi_edge", "n", "rho", "ci_lo", "ci_hi"]].round(3).to_string(index=False))
	ax.axhline(0, color=u.MUTED, lw=.6)
	ax.set_ylim(-.6, 1.02)
	ax.set_xlim(0, 324)
	ax.set_xlabel("Hamming distance to the reference")
	ax.set_ylabel("Spearman rho(U_am, RMSD)")
	ax.set_title(f"rho(U_am, RMSD) in Hamming-distance bins of width {a.bin}, all sampled T pooled\n"
		f"(n = {len(samp)}; bins with >= {a.min_n} frames; band = 95% CI)", loc="left", fontsize=8)
	ax.legend(loc="upper left")
	fig.savefig(a.out, dpi=200)
	print(f"\nSaved -> {a.out}")


if __name__ == "__main__":
	main()
