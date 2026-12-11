"""
rho(U_am, RMSD) against Hamming distance, with and without random sequences, in ONE 3 x 2 figure.

  columns   left: converged temperatures only    right: every sampled temperature (incl. T = 1.5,
            2.5, 5, 7 and the metastable T >= 96 branch). Never pre-equilibration frames.
  rows      1: RMSD to the 1D5R crystal   2: RMSD to the reference's own decode
            3: which temperatures the bin's sampled frames come from (dot area = share)
  lines     black: N sampled frames per bin
            orange: the SAME N sampled frames + N random mutants of the same bin

Every bin holds exactly N sampled frames (and N random ones on the orange line), N the same for
every bin of a column, so no bin is dominated by one kind of sequence. Bins that cannot supply N of
both are left out and named in the log. Random mutants: matched_random*_scores.csv, the reference
with n random positions mutated, n uniform inside each 20-wide bin.

Band: 95% moving-block bootstrap inside each chain (blocks tau_U long, so correlated frames of one
chain are resampled together); random mutants are independent and resampled one by one.

  cd softmax/monte_carlo
  python -u plot_rho_vs_hd_merged.py --hot pten1d5r_study/hot/scores_1dec.csv
"""
import argparse
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uam_vs_rmsd as u  # noqa: E402

BLACK = "#1a1a1a"


def boot_idx(df, rng):
	"""Moving-block bootstrap per chain; block length = tau_U over the actual spacing of the frames
	kept from that chain (they were subsampled, so the scored file's spacing no longer applies)."""
	idx = []
	for lab, g in df.groupby("label"):
		g = g.sort_values("move")
		ii = g.index.to_numpy()
		n = len(ii)
		tau = float(g.tau_U.iloc[0]) if "tau_U" in g else float("nan")
		if lab.startswith("mutbal") or not np.isfinite(tau) or n < 2:
			idx.append(rng.choice(ii, n))
			continue
		sp = max((g.move.iloc[-1] - g.move.iloc[0]) / (n - 1), 1.0)
		b = int(max(1, min(n, round(tau / sp))))
		starts = rng.integers(0, n - b + 1, size=int(math.ceil(n / b)))
		idx.append(np.concatenate([ii[s:s + b] for s in starts])[:n])
	return np.concatenate(idx)


def rho_ci(df, t, n_boot, rng):
	est = u.spearman(df.U_am, df[t])
	if n_boot <= 0 or not np.isfinite(est):
		return est, np.nan, np.nan
	bs = np.array([u.spearman(*(lambda q: (q.U_am, q[t]))(df.loc[boot_idx(df, rng)])) for _ in range(n_boot)])
	bs = bs[np.isfinite(bs)]
	return est, float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def draw_bins(samp, rand, edges, n_per_bin, min_keep, rng):
	"""N per bin of each kind: N = min(n_per_bin, the smallest bin that has >= min_keep of both).

	The random mutants of a bin are drawn from the Hd sub-range the SAMPLED frames of that bin
	actually occupy, not from the whole 20-wide bin. Without that, a bin whose sampled frames
	crowd one edge (Hd 40-60 of the converged set is all 52-59, because no converged temperature
	visits 32-51) would be compared against random mutants spread over the full bin, and the
	random U_am climbs steeply with Hd -- the orange line would then pick up a correlation that
	is really the Hd difference between the two kinds."""
	bs, br = np.digitize(samp.Hd, edges) - 1, np.digitize(rand.Hd, edges) - 1
	avail, sub = [], {}
	for k in range(len(edges) - 1):
		si = samp.index[bs == k]
		if len(si) == 0:
			avail.append((k, 0, 0))
			continue
		lo, hi = int(samp.Hd[si].min()), int(samp.Hd[si].max())
		ri = rand.index[(br == k) & (rand.Hd >= lo) & (rand.Hd <= hi)]
		sub[k] = (si, ri, lo, hi)
		avail.append((k, len(si), len(ri)))
	ok = [(k, a, b) for k, a, b in avail if min(a, b) >= min_keep]
	N = min([n_per_bin] + [min(a, b) for _, a, b in ok])
	dropped = [f"{edges[k]}-{edges[k + 1]} ({a} sampled, {b} random"
		+ (f", sampled Hd {sub[k][2]}-{sub[k][3]}" if k in sub else "") + ")"
		for k, a, b in avail if (k, a, b) not in ok and a + b > 0]
	out, notes = [], []
	for k, a, b in ok:
		si, ri, lo, hi = sub[k]
		out.append((k, samp.loc[rng.choice(si, N, replace=False)], rand.loc[rng.choice(ri, N, replace=False)]))
		if hi - lo < edges[k + 1] - edges[k] - 4:
			notes.append(f"{edges[k]}-{edges[k + 1]}: sampled frames only at Hd {lo}-{hi}")
	return N, out, dropped, notes


def shade_gaps(ax, hd, span=10, hi=324):
	"""Grey out the Hamming distances this set of chains never visits (a gap of >= span), so a
	bin filled from one edge cannot be read as coverage. Returns the gaps."""
	seen = np.zeros(hi + 2, bool)
	seen[np.unique(np.asarray(hd, int))] = True
	gaps, run = [], None
	for x in range(int(np.min(hd)), int(np.max(hd)) + 1):
		if not seen[x]:
			run = x if run is None else run
		elif run is not None:
			if x - run >= span:
				gaps.append((run, x))
			run = None
	for g0, g1 in gaps:
		ax.axvspan(g0, g1, color=u.MUTED, alpha=.13, lw=0, zorder=0)
	return gaps


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--ladder", default=os.path.join(HERE, "energy_rmsd", "scores.csv"))
	ap.add_argument("--hot", default=os.path.join(HERE, "pten1d5r_study", "hot", "scores.csv"))
	ap.add_argument("--controls", default=os.path.join(HERE, "energy_rmsd", "controls_scores.csv"))
	ap.add_argument("--extra", nargs="*", default=None)
	ap.add_argument("--random", nargs="*", default=None,
		help="matched random scores (default: energy_rmsd/matched_random*_scores.csv)")
	ap.add_argument("--bin", type=int, default=20)
	ap.add_argument("--per-bin", type=int, default=200, help="largest N per bin and kind")
	ap.add_argument("--min-keep", type=int, default=30, help="a bin with fewer of either kind is left out")
	ap.add_argument("--n-boot", type=int, default=300)
	ap.add_argument("--seed", type=int, default=0)
	ap.add_argument("--out", default=os.path.join(HERE, "energy_rmsd", "uam_vs_rmsd", "rho_vs_hd_merged.png"))
	a = ap.parse_args()
	if a.extra is None:
		a.extra = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
			("extra_scores.csv", "extra2_scores.csv", "extra3_scores.csv", "band40_scores.csv")) if os.path.isfile(x)]
	if a.random is None:
		a.random = sorted(glob.glob(os.path.join(HERE, "energy_rmsd", "matched_random*_scores.csv")))
	if not a.random:
		raise SystemExit("no matched_random*_scores.csv: score energy_rmsd/matched_random*_frames.tsv first")
	rng = np.random.default_rng(a.seed)
	samp, _, _ = u.load(a)
	rand = pd.concat([pd.read_csv(p) for p in a.random], ignore_index=True)
	rand = rand[rand.frame_id != "reference"].drop_duplicates("frame_id").reset_index(drop=True)
	print(f"random mutants: {len(rand)} from {', '.join(os.path.basename(p) for p in a.random)}")
	edges = u.hd_bins(a.bin)
	w = a.bin
	Ts = sorted(samp["T"].unique())
	cmap, norm = u.t_cmap(Ts)

	plt = u.setup()
	fig, axs = plt.subplots(3, 2, figsize=(11, 8.2), height_ratios=[2, 2, 1.25], sharex=True,
		constrained_layout=True)
	sets = (("converged temperatures only", samp[samp.cls == "converged"]),
		("all sampled temperatures (converged + not)", samp))
	rows = []
	for j, (name, S) in enumerate(sets):
		S = S.reset_index(drop=True)
		N, bins, dropped, notes = draw_bins(S, rand, edges, a.per_bin, a.min_keep, rng)
		print(f"\n== {name}: N = {N} sampled + {N} random per bin, {len(bins)} bins"
			+ (f"; left out: {'; '.join(dropped)}" if dropped else ""))
		for t in notes:
			print(f"   partial bin  {t}")
		for i, (t, lab) in enumerate(u.TARGETS.items()):
			ax = axs[i, j]
			for kind, col in (("sampled", BLACK), ("sampled + random", u.CONTROL)):
				pts = []
				for k, s, r in bins:
					df = s if kind == "sampled" else pd.concat([s, r])
					est, lo, hi = rho_ci(df, t, a.n_boot, rng)
					pts.append((edges[k], (edges[k] + edges[k + 1]) / 2, est, lo, hi))
					rows.append(dict(set=name, target=t, line=kind, lo_edge=edges[k], N=N, rho=est, ci_lo=lo,
						ci_hi=hi))
				b = pd.DataFrame(pts, columns=["lo_edge", "Hd_med", "rho", "ci_lo", "ci_hi"])
				x, y = u.gapped(b, "rho", w)
				_, lo = u.gapped(b, "ci_lo", w)
				_, hi = u.gapped(b, "ci_hi", w)
				ax.fill_between(x, lo, hi, color=col, alpha=.13, lw=0)
				ax.plot(x, y, "-o", ms=3.5, lw=1.5, color=col, label=kind)
			gaps = shade_gaps(ax, S.Hd)
			ax.axhline(0, color=u.MUTED, lw=.6)
			ax.set_ylim(-.6, 1.02)
			ax.set_ylabel(f"rho(U_am, RMSD)\n{lab.split(' (')[0]}", fontsize=7.5)
			if i == 0:
				ax.set_title(f"{name}\nN = {N} sampled per bin (+ {N} random on the orange line); bins of width {w}",
					loc="left", fontsize=8)
			if i == 0 and j == 0:
				ax.legend(loc="lower right")
		ax = axs[2, j]
		gaps = shade_gaps(ax, S.Hd)
		if gaps:
			ax.annotate("no temperature of this set\nsamples the shaded Hd",
				xy=(float(np.mean(gaps[0])), len(Ts) * .55), fontsize=6, color=u.MUTED,
				ha="center", va="center")
		for k, s, r in bins:
			share = s["T"].value_counts(normalize=True)
			for T, f in share.items():
				ax.scatter((edges[k] + edges[k + 1]) / 2, Ts.index(T), s=55 * f + 2, color=cmap(norm(T)), lw=0)
		ax.set_yticks(range(len(Ts)))
		ax.set_yticklabels([f"{T:g}" for T in Ts], fontsize=5.5)
		ax.set_ylabel("T of the sampled\nframes in the bin", fontsize=7.5)
		ax.set_xlabel("Hamming distance to the reference")
		ax.set_xlim(0, 324)
		ax.grid(False)
	fig.suptitle("Spearman rho(U_am, RMSD) in Hamming-distance bins, with and without random mutants. "
		"Bands: 95% CI, moving-block bootstrap within chains (blocks tau_U long).", x=.01, ha="left", fontsize=9)
	fig.savefig(a.out, dpi=200)
	tab = pd.DataFrame(rows)
	tab.to_csv(os.path.splitext(a.out)[0] + ".csv", index=False)
	pd.set_option("display.width", 200)
	print("\n" + tab.round(3).to_string(index=False))
	print(f"\nSaved -> {a.out}")


if __name__ == "__main__":
	main()
