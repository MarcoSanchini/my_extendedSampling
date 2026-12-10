"""
Is U_am additive over single mutations, and where do NATURAL homologues sit?

U_am(s) = sum_{i<j} [log A_ij(s) - log A_ij(ref)]^2 is a squared distance in attention-map
space, so it is not additive by construction; the 324x19 single-mutant scan gives a prediction
that it would be:

    U_add(s) = sum over mutated sites i of dU(i, s_i)        (dU = U of that single mutant)

This script compares U_add with the measured U_am for every scored sequence we have, split by
provenance (sampled frames at each T, random N-point mutants, natural PTEN homologues), and
reports the epistasis ratio U_am / U_add. All CPU: it only reads scored csv files and the
frame files that carry the sequences.

Why it matters for the supervisor's question. If U_am were additive, the sampler's Boltzmann
measure would factorise over sites and the whole landscape would be an independent-site model
anchored on the reference; K-sites would then be "sites whose 19 single mutants are all
expensive" and nothing more. If U_am is strongly SUB-additive, the energy saturates and far
sequences are compressed together. The ratio also says whether natural homologues are rescued
or punished by epistasis relative to random mutants at the same Hamming distance.

  cd softmax/monte_carlo
  python -u uam_additivity.py
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from energy_vs_rmsd import spearman  # noqa: E402


def load_pairs(frames_glob, scores_glob):
	"""Sequences from the frame files joined to the measured U_am from the score files."""
	fr = []
	for p in sorted(set(sum((glob.glob(g) for g in frames_glob), []))):
		d = pd.read_csv(p, sep="\t")
		if "seq" in d:
			fr.append(d[["frame_id", "label", "T", "Hd", "seq"]])
	fr = pd.concat(fr, ignore_index=True).drop_duplicates("frame_id")
	sc = []
	for p in sorted(set(sum((glob.glob(g) for g in scores_glob), []))):
		d = pd.read_csv(p)
		sc.append(d[["frame_id", "U_am", "rmsd_xtal", "plddt"]])
	sc = pd.concat(sc, ignore_index=True).drop_duplicates("frame_id")
	d = fr.merge(sc, on="frame_id", how="inner")
	return d[d.frame_id != "reference"].reset_index(drop=True)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--singles", default=os.path.join(HERE, "pten_natural", "pten_single_mutants.csv"))
	ap.add_argument("--out", default=os.path.join(HERE, "energy_rmsd", "uam_vs_rmsd", "additivity.csv"))
	a = ap.parse_args()
	E = os.path.join(HERE, "energy_rmsd")
	S = os.path.join(HERE, "pten1d5r_study")

	s = pd.read_csv(a.singles)
	dU = {(int(r.site), r.mut_aa): float(r.dU) for r in s.itertuples()}
	ref = {}
	for r in s.itertuples():
		ref[int(r.site)] = r.ref_aa
	L = max(ref) + 1
	refseq = "".join(ref.get(i, "X") for i in range(L))
	print(f"singles: {len(s)} dU values over {len(ref)} sites, reference length {L}")

	groups = {
		"sampled": ([f"{E}/frames.tsv", f"{E}/extra*_frames.tsv", f"{S}/hot/frames.tsv"],
			[f"{E}/scores*.csv", f"{E}/extra*_scores.csv", f"{S}/hot/scores*.csv"]),
		"random": ([f"{E}/controls.tsv", f"{E}/matched_random*_frames.tsv"],
			[f"{E}/controls_scores.csv", f"{E}/matched_random*_scores.csv"]),
		"natural": ([f"{S}/alt_start/bands.tsv", f"{S}/alt_start/candidates.tsv"],
			[f"{S}/alt_start/bands_scores.csv", f"{S}/alt_start/candidates_scores.csv"]),
	}
	rows = []
	for name, (fg, sg) in groups.items():
		d = load_pairs(fg, sg)
		keep = []
		for r in d.itertuples():
			if len(r.seq) != L:
				continue
			tot, miss = 0.0, 0
			for i, (x, y) in enumerate(zip(refseq, r.seq)):
				if x != y:
					v = dU.get((i, y))
					if v is None:
						miss += 1
					else:
						tot += v
			keep.append((r.frame_id, name, r.label, r.T, r.Hd, r.U_am, tot, miss, r.rmsd_xtal, r.plddt))
		rows.extend(keep)
		print(f"{name}: {len(keep)} sequences matched to scores")
	d = pd.DataFrame(rows, columns=["frame_id", "group", "label", "T", "Hd", "U_am", "U_add", "missing",
		"rmsd_xtal", "plddt"])
	d = d[(d.missing == 0) & (d.Hd > 0)]
	d["ratio"] = d.U_am / d.U_add
	d.to_csv(a.out, index=False, float_format="%.6g")

	pd.set_option("display.width", 220)
	print(f"\n== rank agreement between the additive prediction and the measured U_am")
	for g, h in d.groupby("group"):
		print(f"  {g:8s} n {len(h):5d}   Spearman(U_add, U_am) {spearman(h.U_add, h.U_am):+.3f}")

	print(f"\n== epistasis ratio U_am / U_add, by group and Hamming band")
	e = np.array([0, 10, 25, 50, 75, 100, 150, 200, 250, 280, 325])
	tab = []
	for g, h in d.groupby("group"):
		b = np.digitize(h.Hd, e) - 1
		for k in range(len(e) - 1):
			q = h[b == k]
			if len(q) < 3:
				continue
			tab.append(dict(group=g, Hd_lo=e[k], Hd_hi=e[k + 1], n=len(q), Hd_med=q.Hd.median(),
				U_am_med=q.U_am.median(), U_add_med=q.U_add.median(), ratio_med=q.ratio.median(),
				ratio_lo=q.ratio.quantile(.1), ratio_hi=q.ratio.quantile(.9)))
	tab = pd.DataFrame(tab)
	print(tab.round(3).to_string(index=False))

	print(f"\n== the naturals, one line each (U_add is what an independent-site model predicts)")
	n = d[d.group == "natural"].sort_values("Hd")
	print(n[["frame_id", "Hd", "U_am", "U_add", "ratio", "rmsd_xtal", "plddt"]].round(3).to_string(index=False))

	print("\n== at matched Hd (+-8), where does each natural sit?")
	for r in n.itertuples():
		for g in ("sampled", "random"):
			q = d[(d.group == g) & ((d.Hd - r.Hd).abs() <= 8)]
			if len(q) < 5:
				continue
			pct = (q.U_am < r.U_am).mean() * 100
			print(f"  {r.frame_id[:28]:28s} Hd {r.Hd:3d} U_am {r.U_am:8.0f} vs {g:7s} median "
				f"{q.U_am.median():8.0f} (n {len(q):4d}): above {pct:5.1f}% of them")
	print(f"\nSaved -> {a.out}")


if __name__ == "__main__":
	main()
