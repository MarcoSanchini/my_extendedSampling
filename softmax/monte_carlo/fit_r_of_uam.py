"""Fit the deviation as a function of the energy, r = g(U_am), and pick the form by CV.

Marco asked on 2026-12-14 why the curve was fitted as U_am = f(r) and inverted. It should not
be. The energy we sample IS a predicted deviation, so the quantity whose error matters is r,
and least squares on log U_am does not minimise it; with scatter present the two directions are
different curves, E[r | U] != f^-1(E[U | r]), and the gap goes the way of regression to the
mean. The form chosen for U_am(r) is also not automatically the right form for r(U_am), so
this refits every candidate in the useful direction and scores them three ways:

  * in sample, as the error in r (angstroms) and in log r;
  * leave-whole-chains-out CV, because frames of one chain are correlated and a random split
    would measure interpolation between neighbours rather than prediction;
  * on the 800 PRODUCTION frames of the mapped sweep, which no fit has seen and whose
    rmsd_ref is a measured ESM3 decode (energy_rmsd/logquad_scores.csv).

    python -u fit_r_of_uam.py --hot pten1d5r_study/hot/scores_1dec.csv \
        --ladder energy_rmsd/scores_1dec.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
import uam_vs_rmsd as u  # noqa: E402

# The forward fit of 2026-12-11, kept as the baseline to beat.
FWD = (6.731, 2.285, -0.3271)
R_CAP = 25.0


# ----------------------------------------------------------------- the forms
def g_power(U, A, b):
	return A * U ** b


def g_harm(U, A):
	"""The harmonic reading of the folded manifold, r = sqrt(U/A), one parameter."""
	return np.sqrt(U / A)


def g_logquad(U, p, q, s):
	lu = np.log(U)
	return np.exp(p + q * lu + s * lu * lu)


def g_logcubic(U, p, q, s, t):
	lu = np.log(U)
	return np.exp(p + lu * (q + lu * (s + lu * t)))


def g_shift(U, A, U0, b):
	"""A power law with an offset, so that r stays finite as U_am -> 0."""
	return A * (U + U0) ** b


GFORMS = {
	"harm": (g_harm, (782.0,), "r = sqrt(U/A)  (one parameter)"),
	"power": (g_power, (0.03, 0.5), "r = A U^b"),
	"shift": (g_shift, (0.03, 50.0, 0.5), "r = A (U + U0)^b"),
	"logquad": (g_logquad, (0.12, -0.47, 0.066), "log r = p + q log U + s (log U)^2"),
	"logcubic": (g_logcubic, (0.12, -0.47, 0.066, 0.0), "log r = p + q log U + s (log U)^2 + t (log U)^3"),
}


def fit(name, U, r, p0=None):
	"""Least squares on log r. Returns (params, perr, residuals in log10 r)."""
	fn, guess, _ = GFORMS[name]

	def model(x, *p):
		return np.log(np.clip(fn(x, *p), 1e-9, None))

	p, cov = curve_fit(model, U, np.log(r), p0=p0 or guess, maxfev=400000)
	res = (np.log(r) - model(U, *p)) / np.log(10)
	return p, np.sqrt(np.diag(cov)), res


def cv_by_chain(name, d, n_folds=5, seed=0):
	"""Leave-whole-chains-out mean |error| in log10 r."""
	rng = np.random.default_rng(seed)
	groups = d["group"].to_numpy()
	uniq = np.array(sorted(set(groups)))
	fold = {g: i for i, g in zip(rng.integers(0, n_folds, len(uniq)), uniq)}
	err = []
	for k in range(n_folds):
		te = np.array([fold[g] == k for g in groups])
		if te.all() or not te.any():
			continue
		try:
			p, _, _ = fit(name, d.U_am[~te].to_numpy(), d.rmsd_ref[~te].to_numpy())
		except RuntimeError:
			continue
		pred = np.log10(np.clip(GFORMS[name][0](d.U_am[te].to_numpy(), *p), 1e-9, None))
		err.append(np.abs(np.log10(d.rmsd_ref[te].to_numpy()) - pred))
	return float(np.mean(np.concatenate(err))) if err else float("nan")


# ------------------------------------------------------- the forward baseline
def invert_forward(U, a=FWD[0], b=FWD[1], c=FWD[2], r_cap=R_CAP, u_floor=1.0):
	"""f(U_am): the inverted forward fit, as utils.energies.map_U_am_logquad computes it."""
	lr_cap = np.log(r_cap)
	U_cap = np.exp(a + b * lr_cap + c * lr_cap ** 2)
	slope = r_cap / (U_cap * (b + 2 * c * lr_cap))
	U = np.clip(np.asarray(U, float), u_floor, None)
	inner = np.where(U < U_cap, U, u_floor)
	disc = b * b + 4 * c * (np.log(inner) - a)
	r_in = np.exp((-b + np.sqrt(np.clip(disc, 0, None))) / (2 * c))
	return np.where(U < U_cap, r_in, r_cap + slope * (U - U_cap))


# ------------------------------------------------------------------ the data
def training_set(a):
	s, _, _ = u.load(a)
	nat = a.natural or [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
		("natural_scores.csv", "natural2_scores.csv", "natural3_scores.csv")) if os.path.isfile(x)]
	parts = [pd.DataFrame({"rmsd_ref": s.rmsd_ref, "U_am": s.U_am, "kind": "sampled",
		"group": s.label})]
	if nat:
		d = pd.concat([pd.read_csv(p) for p in nat], ignore_index=True)
		d = d[d.frame_id != "reference"].drop_duplicates("frame_id")
		parts.append(pd.DataFrame({"rmsd_ref": d.rmsd_ref, "U_am": d.U_am, "kind": "natural",
			"group": "natural"}))
	out = pd.concat(parts, ignore_index=True)
	return out[(out.U_am > 0) & (out.rmsd_ref > 0)].reset_index(drop=True)


def held_out(path):
	"""The mapped sweep's own frames: U_am recovered from the logged U, decode measured.

	The U_am column of logquad_scores.csv is the TRAJECTORY's U column, which under the map is
	f(U_am) in angstroms; U_am_calc holds the true value only for the --recheck-am rows. Applying
	the forward formula to the logged U recovers the rest exactly (checked below).
	"""
	h = pd.read_csv(path)
	h = h[h.label != "reference"].copy()
	lU = np.log(h.U_am.to_numpy())
	rec = np.exp(FWD[0] + FWD[1] * lU + FWD[2] * lU * lU)
	chk = h.U_am_calc.notna()
	if chk.any():
		ratio = np.median(rec[chk.to_numpy()] / h.U_am_calc[chk].to_numpy())
		print(f"  U_am recovery check on {int(chk.sum())} rechecked frames: median ratio {ratio:.4f}")
	h["uam"] = np.where(chk, h.U_am_calc, rec)
	return h


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--ladder", default=os.path.join(HERE, "energy_rmsd", "scores_1dec.csv"))
	ap.add_argument("--hot", default=os.path.join(HERE, "pten1d5r_study", "hot", "scores_1dec.csv"))
	ap.add_argument("--controls", default=os.path.join(HERE, "energy_rmsd", "controls_scores.csv"))
	ap.add_argument("--extra", nargs="*", default=None)
	ap.add_argument("--random", nargs="*", default=None)
	ap.add_argument("--natural", nargs="*", default=None)
	ap.add_argument("--target", default="rmsd_ref")
	ap.add_argument("--max-T", type=float, default=None, help="drop sampled frames hotter than this")
	ap.add_argument("--decode", default=os.path.join(HERE, "energy_rmsd", "logquad_scores.csv"))
	ap.add_argument("--out-dir", default=os.path.join(HERE, "energy_rmsd", "u_of_rmsd"))
	a = ap.parse_args()
	if a.extra is None:
		a.extra = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
			("extra_scores.csv", "extra2_scores.csv", "extra3_scores.csv", "band40_scores.csv"))
			if os.path.isfile(x)]
	if a.random is None:
		a.random = sorted(glob.glob(os.path.join(HERE, "energy_rmsd", "matched_random*_scores.csv")))
	os.makedirs(a.out_dir, exist_ok=True)

	d = training_set(a)
	if a.max_T is not None:
		d = d[d.kind == "natural"].reset_index(drop=True) if False else d
	U, r = d.U_am.to_numpy(), d.rmsd_ref.to_numpy()
	print(f"\nfitting {len(d)} points ({(d.kind=='sampled').sum()} sampled frames, "
		f"{(d.kind=='natural').sum()} homologues), U_am {U.min():.0f}-{U.max():.0f}, "
		f"r {r.min():.2f}-{r.max():.2f} A, {d.group.nunique()} chains for the CV")

	rows, fits = [], {}
	for name in GFORMS:
		p, perr, res = fit(name, U, r)
		fits[name] = p
		pred = GFORMS[name][0](U, *p)
		rows.append(dict(form=name, params=", ".join(f"{v:.4g}+-{e:.2g}" for v, e in zip(p, perr)),
			rmse_log10=float(np.sqrt(np.mean(res ** 2))), mae_log10=float(np.mean(np.abs(res))),
			cv_mae_log10=cv_by_chain(name, d), factor=float(10 ** np.sqrt(np.mean(res ** 2))),
			bias_A=float(np.mean(pred - r)), mae_A=float(np.mean(np.abs(pred - r))),
			R2_log=float(1 - np.var(res * np.log(10)) / np.var(np.log(r)))))
	pred = invert_forward(U)
	rows.append(dict(form="FORWARD inverted", params=f"a,b,c = {FWD}", rmse_log10=np.nan,
		mae_log10=float(np.mean(np.abs(np.log10(pred / r)))), cv_mae_log10=np.nan, factor=np.nan,
		bias_A=float(np.mean(pred - r)), mae_A=float(np.mean(np.abs(pred - r))), R2_log=np.nan))
	tab = pd.DataFrame(rows)
	pd.set_option("display.width", 240)
	print("\n== forms for r(U_am), sorted by leave-chains-out CV (errors in log10 r unless marked A)")
	print(tab.sort_values("cv_mae_log10").round(4).to_string(index=False))
	tab.to_csv(os.path.join(a.out_dir, "r_of_uam_fits.csv"), index=False)

	# per-regime, since the whole argument for the all-T fit was that it works in both
	print("\n== mean |error| in angstroms by regime")
	bands = [(0, 1.5, "folded, r < 1.5 A"), (1.5, 4, "1.5-4 A"), (4, 12, "4-12 A"), (12, 1e9, "> 12 A")]
	hdr = f"{'form':>17s} " + " ".join(f"{lab:>18s}" for _, _, lab in bands)
	print(hdr)
	for name in list(GFORMS) + ["FORWARD inverted"]:
		pr = invert_forward(U) if name == "FORWARD inverted" else GFORMS[name][0](U, *fits[name])
		cells = []
		for lo, hi, _ in bands:
			m = (r >= lo) & (r < hi)
			cells.append(f"{np.mean(np.abs(pr[m] - r[m])):18.3f}" if m.any() else f"{'-':>18s}")
		print(f"{name:>17s} " + " ".join(cells))

	# homologues and held-out randoms, read against the chosen curve
	print("\n== groups against each curve (median predicted/measured ratio)")
	rnd = pd.concat([pd.read_csv(p) for p in a.random], ignore_index=True) if a.random else None
	for name in list(GFORMS) + ["FORWARD inverted"]:
		def pr(x):
			return invert_forward(x) if name == "FORWARD inverted" else GFORMS[name][0](x, *fits[name])
		bits = []
		for kind in ("sampled", "natural"):
			m = (d.kind == kind).to_numpy()
			bits.append(f"{kind} {np.median(pr(U[m]) / r[m]):.3f}")
		if rnd is not None and len(rnd):
			rr = rnd[(rnd.U_am > 0) & (rnd[a.target] > 0)]
			bits.append(f"random (held out) {np.median(pr(rr.U_am.to_numpy()) / rr[a.target].to_numpy()):.3f}")
		print(f"  {name:>17s}: " + ", ".join(bits))

	if not os.path.isfile(a.decode):
		print(f"\n{a.decode} missing: skipping the decode test."); return
	print(f"\n== the decode test: production frames no fit has seen ({a.decode})")
	h = held_out(a.decode)
	hu, hr = h.uam.to_numpy(), h.rmsd_ref.to_numpy()
	out = []
	for name in list(GFORMS) + ["FORWARD inverted"]:
		p = invert_forward(hu) if name == "FORWARD inverted" else GFORMS[name][0](hu, *fits[name])
		out.append(dict(form=name, n=len(h), bias_A=float(np.mean(p - hr)),
			mae_A=float(np.mean(np.abs(p - hr))),
			median_ratio=float(np.median(p / hr)),
			cold_bias_A=float(np.mean((p - hr)[hr < 2])),
			hot_bias_A=float(np.mean((p - hr)[hr >= 2]))))
	od = pd.DataFrame(out).sort_values("mae_A")
	print(od.round(4).to_string(index=False))
	od.to_csv(os.path.join(a.out_dir, "r_of_uam_decode.csv"), index=False)
	print(f"\n-> {a.out_dir}/r_of_uam_fits.csv, r_of_uam_decode.csv")


if __name__ == "__main__":
	main()
