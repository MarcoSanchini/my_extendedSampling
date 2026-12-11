"""
The three experiments of uam_dilemma.tex section 9, analysed. CPU, reads only scored files.

  A  energy_rmsd/natural_scores.csv       127 natural PTEN homologues, Hd 2-175
  B  energy_rmsd/block_scores.csv         25 scattered + 25 block-clustered random mutants
                                          at each of N = 25, 50, 75, 100, 150, 200
  C  pten_natural/pten_single_mutants_fromT2.csv   the 324x19 scan redone from an
                                          off-reference background, against the reference's own

  cd softmax/monte_carlo && python -u analyse_experiments_abc.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from energy_vs_rmsd import spearman, partial_spearman  # noqa: E402


def auc(hi, lo):
	"""P(a draw from hi ranks above a draw from lo), ties counted as half."""
	r = pd.Series(np.concatenate([hi, lo])).rank().to_numpy()
	n = len(hi)
	return float((r[:n].sum() - n * (n + 1) / 2) / (n * len(lo)))


def cmd_a(a, E="U_am"):
	n = pd.read_csv(a.natural)
	n = n[n.frame_id != "reference"]
	s = pd.concat([pd.read_csv(p) for p in a.sampled if os.path.isfile(p)], ignore_index=True)
	s = s[s.frame_id != "reference"]
	r = pd.concat([pd.read_csv(p) for p in a.random if os.path.isfile(p)], ignore_index=True)
	r = r[r.frame_id != "reference"]
	print(f"\n=== A [{E}]. {len(n)} natural homologues, Hd {n.Hd.min()}-{n.Hd.max()}")
	print(f"    they fold: RMSD median {n.rmsd_xtal.median():.2f} A, "
		f"{(n.rmsd_xtal > 3).sum()} of {len(n)} above 3 A; TM median {n.tm_xtal.median():.3f}; "
		f"pLDDT {n.plddt.min():.0f}-{n.plddt.max():.0f}")
	print(f"    rho(Hd, {E}) among the naturals {spearman(n.Hd, n[E]):+.3f}")
	rows = []
	for lo in range(0, 180, a.bin):
		g = n[(n.Hd >= lo) & (n.Hd < lo + a.bin)]
		if not len(g):
			continue
		ss = s[(s.Hd >= lo) & (s.Hd < lo + a.bin)]
		rr = r[(r.Hd >= lo) & (r.Hd < lo + a.bin)]
		ps = np.mean([(ss[E] < u).mean() * 100 for u in g[E]]) if len(ss) else np.nan
		pr = np.mean([(rr[E] < u).mean() * 100 for u in g[E]]) if len(rr) else np.nan
		rows.append(dict(Hd_lo=lo, n_nat=len(g), nat_U=g[E].median(),
			sampled_U=ss[E].median() if len(ss) else np.nan,
			random_U=rr[E].median() if len(rr) else np.nan,
			pct_vs_sampled=ps, pct_vs_random=pr, nat_rmsd=g.rmsd_xtal.median()))
	t = pd.DataFrame(rows)
	print(t.round(1).to_string(index=False))
	return t


def cmd_b(a, E="U_am"):
	b = pd.read_csv(a.block)
	b = b[b.frame_id != "reference"].copy()
	b["kind"] = np.where(b.label.str.startswith("blk"), "block", "scattered")
	b["n"] = b.label.str.replace("blk", "", regex=False).str.replace("scat", "", regex=False).astype(int)
	print(f"\n=== B [{E}]. {len(b)} controls: the same mutation count placed in blocks of ten or scattered")
	rows = []
	for n, g in b.groupby("n"):
		k, s = g[g.kind == "block"], g[g.kind == "scattered"]
		rows.append(dict(N=n, scat_U=s[E].median(), blk_U=k[E].median(),
			ratio=k[E].median() / s[E].median(), scat_rmsd=s.rmsd_xtal.median(),
			blk_rmsd=k.rmsd_xtal.median(), scat_plddt=s.plddt.median(), blk_plddt=k.plddt.median(),
			auc_U=auc(k[E].values, s[E].values), auc_rmsd=auc(k.rmsd_xtal.values, s.rmsd_xtal.values)))
	t = pd.DataFrame(rows)
	print(t.round(3).to_string(index=False))
	print("    auc_U above 0.5 means U_am charges MORE for clustered damage; auc_rmsd above 0.5 means "
		"the decoded structure really is worse for it.")
	return t


def cmd_c(a):
	ref = pd.read_csv(a.singles)
	bg = pd.read_csv(a.from_seq)
	m = ref.merge(bg, on=["site", "mut_aa"], suffixes=("_ref", "_bg"))
	print(f"\n=== C. the 324x19 scan from an off-reference background, against the reference's own table")
	print(f"    reference table dU {ref.dU.min():.0f} to {ref.dU.max():.0f}, all positive "
		f"(U(ref) = 0 is the minimum)")
	print(f"    background table dU {bg.dU.min():.0f} to {bg.dU.max():.0f}, {100 * (bg.dU < 0).mean():.0f}% negative")
	print(f"    {len(m)} substitutions in common")
	print(f"    POOLED   Spearman {spearman(m.dU_ref, m.dU_bg):+.3f}")
	rs, w = [], []
	for s, g in m.groupby("site"):
		if len(g) >= 5:
			r = spearman(g.dU_ref, g.dU_bg)
			if np.isfinite(r):
				rs.append(r)
				w.append(len(g))
	print(f"    WITHIN SITE  {np.average(rs, weights=w):+.3f} over {len(rs)} sites (median {np.median(rs):+.3f})")
	pa, pb = ref.groupby("site").dU.mean(), bg.groupby("site").dU.mean()
	j = pd.concat([pa.rename("ref"), pb.rename("bg")], axis=1).dropna()
	print(f"    PER SITE mean dU, {len(j)} sites: {spearman(j.ref, j.bg):+.3f}")
	return pd.DataFrame([dict(pooled=spearman(m.dU_ref, m.dU_bg), within_site=np.average(rs, weights=w),
		per_site=spearman(j.ref, j.bg), n=len(m))])


def cmd_additivity(a):
	"""The state-level additivity of uam_dilemma.tex section 7, with Hd partialled out inside each T.
	The pooled +0.993 rides on the Hamming spread; this column is the honest one."""
	d = pd.read_csv(a.additivity)
	s = d[d.group == "sampled"]
	print("\n=== state-level additivity inside one temperature, Hd partialled out")
	rows = []
	for T, g in s.groupby("T"):
		if len(g) < 100:
			continue
		rows.append(dict(T=T, n=len(g), Hd_lo=g.Hd.min(), Hd_hi=g.Hd.max(), rho=spearman(g.U_add, g.U_am),
			rho_given_Hd=partial_spearman(g.U_add, g.U_am, g.Hd), rho_Hd=spearman(g.Hd, g.U_am),
			ratio=g.ratio.median()))
	t = pd.DataFrame(rows)
	print(t.round(3).to_string(index=False))
	return t


def main():
	ap = argparse.ArgumentParser()
	E = os.path.join(HERE, "energy_rmsd")
	ap.add_argument("--natural", default=os.path.join(E, "natural_scores.csv"))
	ap.add_argument("--block", default=os.path.join(E, "block_scores.csv"))
	ap.add_argument("--singles", default=os.path.join(HERE, "pten_natural", "pten_single_mutants.csv"))
	ap.add_argument("--from-seq", default=os.path.join(HERE, "pten_natural", "pten_single_mutants_fromT2.csv"))
	ap.add_argument("--additivity", default=os.path.join(E, "uam_vs_rmsd", "additivity.csv"))
	ap.add_argument("--sampled", nargs="*", default=[os.path.join(E, f) for f in
		("scores.csv", "extra_scores.csv", "extra2_scores.csv")])
	ap.add_argument("--random", nargs="*", default=[os.path.join(E, f) for f in
		("matched_random_scores.csv", "matched_random2_scores.csv")])
	ap.add_argument("--bin", type=int, default=20)
	ap.add_argument("--energies", nargs="*", default=["U_am"],
		help="energy columns for A and B, e.g. U_am U_ce_ref")
	ap.add_argument("--out-dir", default=os.path.join(E, "uam_vs_rmsd"))
	ap.add_argument("--jobs", nargs="*", default=None, choices=["A", "B", "C", "add"],
		help="which analyses to run (default: all). A needs --sampled/--random, C needs the scans.")
	a = ap.parse_args()
	pd.set_option("display.width", 220)
	jobs = []
	for E in a.energies:
		sfx = "" if E == "U_am" else "_" + E
		jobs += [(f"A_naturals{sfx}", lambda a, E=E: cmd_a(a, E)),
			(f"B_blocks{sfx}", lambda a, E=E: cmd_b(a, E))]
	jobs += [("C_background", cmd_c), ("additivity_within_T", cmd_additivity)]
	if a.jobs is not None:
		want = {"A": "A_naturals", "B": "B_blocks", "C": "C_background", "add": "additivity_within_T"}
		keep = tuple(want[j] for j in a.jobs)
		jobs = [(n, f) for n, f in jobs if n.startswith(keep)]
	os.makedirs(a.out_dir, exist_ok=True)
	for name, fn in jobs:
		try:
			fn(a).to_csv(os.path.join(a.out_dir, f"{name}.csv"), index=False, float_format="%.4f")
		except FileNotFoundError as e:
			print(f"\n[skip] {name}: {e}")
	print(f"\ntables -> {a.out_dir}")


if __name__ == "__main__":
	main()
