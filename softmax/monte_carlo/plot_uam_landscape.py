"""
The picture behind the supervisor's question: the energy against Hamming distance for the three
kinds of sequence we can put on one axis, under BOTH energies.

  blue    the sampler's own equilibrium frames, coloured by temperature
  orange  random mutants of the reference (N random positions replaced)
  green   natural PTEN homologues from the family alignment, which all fold

  left    U_am, the attention-map distance the sampler uses (0 at the reference, log scale)
  right   U_ce, the cross-entropy of the structure logits against the reference's structure
          tokens, which the sampler has never used (lambda_ce = 0 all along). It starts at
          2.397 nats at the reference, so the dashed line is its floor, not zero.

Both panels are the same sequences, so the pair shows what changes when the energy changes:
inside the folded band the green stars sit on top of the orange cloud under U_am and below it
under U_ce (AUC 0.64 against 0.75 at Hd 0-60).

  cd softmax/monte_carlo && python -u plot_uam_landscape.py
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uam_vs_rmsd as u  # noqa: E402

GREEN = "#15803d"
XLAB = {"Hd": "Hamming distance to the reference",
	"rmsd_ref": "CA RMSD to the reference's own ESM3 decode (A)",
	"rmsd_xtal": "CA RMSD to the 1D5R crystal (A)"}
# U_ce of the reference against its own structure tokens: the floor of the right panel.
U_CE_REF = 2.3974

# column, axis label, floor to mark, log scale?
PANELS = [("U_am", "U_am (attention-map energy)", None, True),
	("U_ce_ref", "U_ce (structure-logit cross-entropy, nats)", U_CE_REF, False)]


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--ladder", default=os.path.join(HERE, "energy_rmsd", "scores.csv"))
	ap.add_argument("--hot", default=os.path.join(HERE, "pten1d5r_study", "hot", "scores.csv"))
	ap.add_argument("--controls", default=os.path.join(HERE, "energy_rmsd", "controls_scores.csv"))
	ap.add_argument("--extra", nargs="*", default=None)
	ap.add_argument("--random", nargs="*", default=None)
	ap.add_argument("--natural", nargs="*", default=None)
	ap.add_argument("--x", default="Hd", choices=["Hd", "rmsd_ref", "rmsd_xtal"],
		help="x axis: Hamming distance, RMSD to the reference's own ESM3 decode, or to the crystal")
	ap.add_argument("--converged-only", action="store_true",
		help="drop the temperatures that have not been shown to be equilibrated (1.5, 2.5, 5, 7 and "
		"the metastable T >= 96 branch) and the random mutants outside the Hd range the rest covers")
	ap.add_argument("--out", default=None)
	a = ap.parse_args()
	if a.out is None:
		a.out = os.path.join(HERE, "energy_rmsd", "uam_vs_rmsd",
			("uam_landscape" if a.x == "Hd" else f"uam_landscape_{a.x}")
			+ ("_converged" if a.converged_only else "") + ".png")
	if a.extra is None:
		a.extra = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
			("extra_scores.csv", "extra2_scores.csv", "extra3_scores.csv", "band40_scores.csv"))
			if os.path.isfile(x)]
	if a.random is None:
		a.random = sorted(glob.glob(os.path.join(HERE, "energy_rmsd", "matched_random*_scores.csv")))
	if a.natural is None:
		a.natural = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
			("natural_scores.csv", "natural2_scores.csv", "natural3_scores.csv")) if os.path.isfile(x)]

	s, _, _ = u.load(a)
	def cat(paths):
		if not paths:
			return pd.DataFrame(columns=["Hd", "U_am", "U_ce_ref"])
		d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
		return d[d.frame_id != "reference"].drop_duplicates("frame_id")
	r, n = cat(a.random), cat(a.natural)
	if a.converged_only:
		# Only the temperatures the two-start test has passed, and only the random mutants in the
		# Hamming range those temperatures reach -- a control at Hd 310 belongs to a temperature
		# that is no longer on the plot.
		s = s[s.cls == "converged"]
		lo, hi = int(s.Hd.min()), int(s.Hd.max())
		n_r = len(r)
		r = r[(r.Hd >= lo) & (r.Hd <= hi)]
		print(f"converged temperatures only: T {sorted(s['T'].unique())}, Hd {lo}-{hi}; "
			f"random mutants {len(r)} of {n_r}")
	print(f"sampled {len(s)}, random {len(r)}, natural {len(n)} "
		f"({', '.join(os.path.basename(p) for p in a.natural)})")
	if "U_ce_ref" not in s:
		raise SystemExit("the ladder scores have no U_ce_ref column; rescore it")

	plt = u.setup()
	cmap, norm = u.t_cmap(sorted(s["T"].dropna().unique()))
	fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
	for ax, (col, lab, floor, logy) in zip(axs, PANELS):
		ax.scatter(s[a.x], s[col], c=s["T"], cmap=cmap, norm=norm, s=4, lw=0, alpha=.5)
		ax.scatter(r[a.x], r[col], s=7, lw=0, color=u.CONTROL, alpha=.5,
			label=f"random mutants (n {len(r)})")
		ax.scatter(n[a.x], n[col], s=55, marker="*", color=GREEN, edgecolors="white", lw=.4,
			label=f"natural homologues (n {len(n)}, all fold)")
		if floor is not None:
			ax.axhline(floor, color=u.MUTED, lw=.8, ls="--")
			ax.text(.99, floor, " the reference itself", fontsize=6.5, color=u.MUTED, va="bottom",
				ha="right", transform=ax.get_yaxis_transform())
		if logy:
			ax.set_yscale("log")
		ax.set_ylabel(lab)
		ax.set_xlabel(XLAB[a.x])
		if a.x == "Hd":
			ax.set_xlim(0, 324)
		else:
			ax.set_xlim(0, float(np.nanpercentile(pd.concat([s[a.x], r[a.x], n[a.x]]), 99.9)) * 1.02)
		# The sampled points are colour-mapped by T, so their legend entry is a proxy marker in
		# the middle of the ramp; the colour bar carries the scale.
		from matplotlib.lines import Line2D
		h, lab_txt = ax.get_legend_handles_labels()
		proxy = Line2D([], [], ls="", marker="o", ms=5, color=cmap(norm(np.sqrt(
			s["T"].min() * s["T"].max()))))
		ax.legend([proxy] + h,
			[f"sampled frames (n {len(s)}, T {s['T'].min():g}-{s['T'].max():g})"] + lab_txt,
			loc="upper left", fontsize=7)
	TITLES = {
		"Hd": ("U_am: the homologues sit above every sampled frame at the same distance,\n"
			"and are indistinguishable from random mutants below Hd ~ 60",
			"U_ce: the same homologues stay within ~1 nat of the reference,\n"
			"below the random cloud from Hd ~ 20 up"),
		"rmsd_ref": ("U_am against structural deviation: the three kinds lie on ONE curve,\n"
			"so over the range they share U_am is close to a function of the decode alone",
			"U_ce separates them at the same deviation: at 1-2 A the medians are "
			+ " / ".join(f"{g[g[a.x].between(1, 2)]['U_ce_ref'].median():.2f}" for g in (n, r, s))
			+ "\nnatural / random / sampled -- the naturals have the best structural agreement"),
	}
	TITLES["rmsd_xtal"] = TITLES["rmsd_ref"]
	axs[0].set_title(TITLES[a.x][0], loc="left", fontsize=8)
	axs[1].set_title(TITLES[a.x][1], loc="left", fontsize=8)
	sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
	fig.colorbar(sm, ax=axs, shrink=.85, pad=.01).set_label("sampler T")
	fig.savefig(a.out, dpi=200)
	print(f"Saved -> {a.out}")
	# The numbers the captions claim, recomputed from what was actually plotted.
	for col, lab, _, _log in PANELS:
		for lo, hi in ((0, 60), (20, 80), (80, 180)):
			g, rr = n[(n.Hd >= lo) & (n.Hd < hi)], r[(r.Hd >= lo) & (r.Hd < hi)]
			if len(g) and len(rr):
				pct = float(np.mean([(rr[col] < v).mean() for v in g[col]]) * 100)
				print(f"  {lab.split(' (')[0]:6s} Hd {lo:3d}-{hi:3d}: {len(g):3d} naturals at the "
					f"{pct:5.1f}th percentile of {len(rr)} random mutants")
	print("  median energy inside a window of the x axis, sampled / random / natural:")
	for lo, hi in ((1, 2), (2, 3), (4, 6), (9, 11)) if a.x != "Hd" else ():
		cells = []
		for col, lab, _, _log in PANELS:
			v = []
			for g in (s, r, n):
				w = g[(g[a.x] >= lo) & (g[a.x] < hi)]
				v.append(f"{w[col].median():.3g}" if len(w) >= 5 else "-")
			cells.append(f"{col}: " + " / ".join(v))
		print(f"    {lo}-{hi}: " + "   ".join(cells))


if __name__ == "__main__":
	main()
