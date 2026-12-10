"""
The picture behind the supervisor's question: U_am against Hamming distance for the three
kinds of sequence we can place on the same axis.

  blue    the sampler's own equilibrium frames, coloured by temperature
  orange  random mutants of the reference (N random positions replaced)
  green   natural PTEN homologues from the family alignment, which all fold (RMSD 2.0-2.8 A)

Left: U_am itself, log scale. Right: U_am divided by the additive prediction from the 324x19
single-mutant scan, which says whether the mutations in a sequence cost more or less together
than they do one at a time.

  cd softmax/monte_carlo && python -u plot_uam_landscape.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uam_vs_rmsd as u  # noqa: E402

GREEN = "#15803d"


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--additivity", default=os.path.join(HERE, "energy_rmsd", "uam_vs_rmsd", "additivity.csv"))
	ap.add_argument("--out", default=os.path.join(HERE, "energy_rmsd", "uam_vs_rmsd", "uam_landscape.png"))
	a = ap.parse_args()
	d = pd.read_csv(a.additivity)
	d = d[(d.U_am > 0) & (d.U_add > 0)]            # U_am 0 marks a row score never recomputed
	s, r, n = (d[d.group == g] for g in ("sampled", "random", "natural"))
	plt = u.setup()
	cmap, norm = u.t_cmap(sorted(s["T"].dropna().unique()))
	fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
	ax = axs[0]
	ax.scatter(s.Hd, s.U_am, c=s["T"], cmap=cmap, norm=norm, s=4, lw=0, alpha=.5)
	ax.scatter(r.Hd, r.U_am, s=7, lw=0, color=u.CONTROL, alpha=.5, label=f"random mutants (n {len(r)})")
	ax.scatter(n.Hd, n.U_am, s=55, marker="*", color=GREEN, edgecolors="white", lw=.4,
		label=f"natural homologues (n {len(n)}, all fold)")
	ax.set_yscale("log")
	ax.set_ylabel("U_am (attention-map energy)")
	ax.set_title("Natural homologues cost 5-40x what the sampler's own frames cost\nat the same distance "
		"from the reference", loc="left", fontsize=8)
	ax.legend(loc="lower right", fontsize=7)
	ax = axs[1]
	for g, col, lab in ((s, None, "sampled"), (r, u.CONTROL, "random"), (n, GREEN, "natural")):
		if col is None:
			ax.scatter(g.Hd, g.ratio, c=g["T"], cmap=cmap, norm=norm, s=4, lw=0, alpha=.5)
		else:
			ax.scatter(g.Hd, g.ratio, s=7 if lab == "random" else 55, marker="o" if lab == "random" else "*",
				color=col, lw=0, alpha=.5 if lab == "random" else 1)
	ax.axhline(1, color=u.MUTED, lw=.8, ls="--")
	ax.text(4, 1.05, "additive", fontsize=6.5, color=u.MUTED)
	ax.set_yscale("log")
	ax.set_ylabel("U_am / sum of the single-mutant costs")
	ax.set_title("Sampled frames are sub-additive at a near-constant 0.4;\nrandom mutations cost up to 7x "
		"more together than apart", loc="left", fontsize=8)
	for ax in axs:
		ax.set_xlabel("Hamming distance to the reference")
		ax.set_xlim(0, 324)
	sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
	fig.colorbar(sm, ax=axs, shrink=.85, pad=.01).set_label("sampler T")
	fig.savefig(a.out, dpi=200)
	print(f"Saved -> {a.out}")
	print(f"sampled {len(s)}, random {len(r)}, natural {len(n)}")


if __name__ == "__main__":
	main()
