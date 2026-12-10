"""
Would a supervised model do U_am's variant-prediction job better, and what does U_am add that
cheap features do not?

Marco's supervisor asked (2026-12-10) whether, if predicting tumour variants and K-sites is the
aim, a random forest trained for the job would be the better tool. This script answers both
halves on the PTEN data already in the repo, CPU only:

  1  How much of U_am's agreement with the experiments is explained by trivial features
     (burial, the family MSA, which residue replaces which)? Random forests on
       cheap    = RSA, family/ortholog entropy, domain, position, wt and mut identity,
                  hydropathy / volume / charge / polarity deltas
       cheap+U  = the same plus log10 dU_am (and dU_ce where available)
     If U_am adds nothing on top of cheap, it IS burial plus a substitution matrix.

  2  Can a supervised model beat the unsupervised energy on the same task? That is a different
     question from 1 and the answer is expected to be yes; the point is the SIZE of the gap
     and the price, which is a label.

CROSS-VALIDATION IS GROUPED BY SITE. Both labels are strongly site-structured (a buried site
tolerates nothing), so a random split lets the forest memorise site means from other
substitutions AT THE SAME SITE and reports a number no predictor could achieve on an unseen
site. Every figure quoted must be the grouped one. The within-site Spearman is reported too,
which is the comparison U_am wins per [[pten-mutant-scan]].

  cd softmax/monte_carlo && python -u uam_vs_randomforest.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from energy_vs_rmsd import spearman  # noqa: E402

# Kyte-Doolittle hydropathy, residue volume (A^3), charge at pH 7, polarity flag, and the
# two residues whose backbone behaviour is special. Values are standard textbook scales.
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8,
	K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2,
	I=166.7, L=166.7, K=168.6, M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)
CHG = dict(D=-1, E=-1, K=1, R=1, H=0.1)
POLAR = set("STNQYCHKRDE")
AA = "ACDEFGHIKLMNPQRSTVWY"


def features(d, site_cols, with_energy):
	X = pd.DataFrame(index=d.index)
	for c in site_cols:
		X[c] = d[c].astype(float)
	X["position"] = d.site.astype(float)
	for a in AA:
		X[f"wt_{a}"] = (d.wt_aa == a).astype(float)
		X[f"mut_{a}"] = (d.mut_aa == a).astype(float)
	X["d_hydropathy"] = [KD.get(m, 0) - KD.get(w, 0) for w, m in zip(d.wt_aa, d.mut_aa)]
	X["d_volume"] = [VOL.get(m, 0) - VOL.get(w, 0) for w, m in zip(d.wt_aa, d.mut_aa)]
	X["d_charge"] = [CHG.get(m, 0) - CHG.get(w, 0) for w, m in zip(d.wt_aa, d.mut_aa)]
	X["d_polar"] = [(m in POLAR) - (w in POLAR) for w, m in zip(d.wt_aa, d.mut_aa)]
	X["to_pro"] = (d.mut_aa == "P").astype(float)
	X["from_gly"] = (d.wt_aa == "G").astype(float)
	for c in ("domain",):
		for v in sorted(d[c].dropna().unique()):
			X[f"{c}_{v}"] = (d[c] == v).astype(float)
	if with_energy:
		for c in with_energy:
			X[c] = d[c].astype(float)
	return X.fillna(X.median(numeric_only=True)).fillna(0.0)


def grouped_cv(X, y, groups, seed, n_splits=5):
	from sklearn.ensemble import RandomForestRegressor
	from sklearn.model_selection import GroupKFold
	pred = np.full(len(y), np.nan)
	for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
		m = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=seed)
		m.fit(X.iloc[tr], y.iloc[tr])
		pred[te] = m.predict(X.iloc[te])
	return pred


def within_site(d, pred, y):
	rs, w = [], []
	for s, g in d.assign(_p=pred, _y=y).groupby("site"):
		if g._y.notna().sum() >= 4:
			r = spearman(g._p, g._y)
			if np.isfinite(r):
				rs.append(r)
				w.append(len(g))
	return float(np.average(rs, weights=w)) if rs else np.nan


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--variants", default=os.path.join(HERE, "pten_natural", "pten_mutants_variant_level_Uam.csv"))
	ap.add_argument("--ce", default=os.path.join(HERE, "pten_natural", "pten_mutants_variant_level_ce_fp32.csv"))
	ap.add_argument("--sites", default=os.path.join(HERE, "pten_natural", "pten_site_table.csv"))
	ap.add_argument("--seed", type=int, default=0)
	ap.add_argument("--out", default=os.path.join(HERE, "energy_rmsd", "uam_vs_rmsd", "randomforest.csv"))
	a = ap.parse_args()

	d = pd.read_csv(a.variants)
	if os.path.isfile(a.ce):
		ce = pd.read_csv(a.ce)[["site", "mut_aa", "log10_dU"]].rename(columns={"log10_dU": "log10_dU_ce"})
		d = d.merge(ce, on=["site", "mut_aa"], how="left")
	st = pd.read_csv(a.sites)
	keep = ["site", "rsa", "nat_family_entropy", "nat_orthologs_entropy", "nat_pdomain_entropy", "domain"]
	d = d.merge(st[keep], on="site", how="left")
	site_cols = ["rsa", "nat_family_entropy", "nat_orthologs_entropy", "nat_pdomain_entropy"]
	print(f"{len(d)} variants, {d.site.nunique()} sites")

	targets = {"abundance_2021": "VAMP-seq abundance 2021", "activity": "Mighell activity"}
	sets = {"cheap (no energy)": [], "U_am alone": ["log10_dU"], "cheap + U_am": ["log10_dU"]}
	if "log10_dU_ce" in d:
		sets["cheap + U_am + U_ce"] = ["log10_dU", "log10_dU_ce"]
	rows = []
	for tcol, tname in targets.items():
		q = d[d[tcol].notna()].copy()
		y = q[tcol]
		# the energy on its own, unsupervised: -dU should rise with the experimental score
		r_raw = spearman(-q.log10_dU, y)
		r_raw_ws = within_site(q, -q.log10_dU, y)
		print(f"\n=== {tname}: {len(q)} measured variants, {q.site.nunique()} sites")
		print(f"  U_am unsupervised (-log10 dU)          pooled {r_raw:+.3f}   within site {r_raw_ws:+.3f}")
		rows.append(dict(target=tcol, model="U_am unsupervised", n=len(q), pooled=r_raw, within_site=r_raw_ws))
		for name, extra in sets.items():
			X = features(q, site_cols, extra if "cheap" in name else [])
			if name == "U_am alone":
				X = q[["log10_dU"]].astype(float)
			p = grouped_cv(X, y, q.site, a.seed)
			rp, rw = spearman(p, y), within_site(q, p, y)
			print(f"  RF {name:22s} ({X.shape[1]:3d} features)  pooled {rp:+.3f}   within site {rw:+.3f}")
			rows.append(dict(target=tcol, model=f"RF {name}", n=len(q), n_feat=X.shape[1], pooled=rp,
				within_site=rw))
	out = pd.DataFrame(rows)
	out.to_csv(a.out, index=False, float_format="%.4f")
	print(f"\nSaved -> {a.out}")
	print("\nAll RF numbers are 5-fold GroupKFold by SITE (no site appears in both train and test).")


if __name__ == "__main__":
	main()
