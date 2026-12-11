"""
U_am as a function of the decoded structure's deviation -- the supervisor's proposal of
2026-12-11: fit the relation on the SAMPLED frames at every temperature plus the natural
homologues, with no random sequences, and read it as an energy that depends on the structure
alone.

  cd softmax/monte_carlo && python -u fit_u_of_rmsd.py --hot pten1d5r_study/hot/scores_1dec.csv

Four forms, all fitted to log U (the energy spans three decades, so a least-squares fit on U
itself would see only the saturated end):

  power      U = A r^b
  hill       U = Umax r^b / (K^b + r^b)
  satexp     U = Umax (1 - exp(-(r/r0)^b))
  logquad    log U = a + b log r + c (log r)^2

Errors are reported in log10 units: 0.05 means a typical factor of 1.12 in U. The honest
error bar is the GROUPED cross-validation (leave whole chains out), because frames of one
chain are correlated and an ordinary split would flatter the fit.

The test that matters for the physics is in the residual table: whether the natural
homologues sit on the curve fitted to the sampler's own frames. If they do, "homologues are
outliers at matched Hamming distance" and "homologues are typical at matched RMSD" are both
true, and the energy's whole quarrel with evolution is about sequence distance, not structure.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uam_vs_rmsd as u  # noqa: E402

GREEN = "#15803d"


def f_power(r, A, b):
	return A * r ** b


def f_hill(r, Umax, K, b):
	return Umax * r ** b / (K ** b + r ** b)


def f_satexp(r, Umax, r0, b):
	return Umax * (1.0 - np.exp(-((r / r0) ** b)))


def f_quad(r, A):
	"""A harmonic restraint in structure space: one parameter, the stiffness."""
	return A * r ** 2


def f_logquad(r, a, b, c):
	lr = np.log(r)
	return np.exp(a + b * lr + c * lr * lr)


FORMS = {
	"quad": (f_quad, (8e2,), "U = A r^2 (harmonic restraint, one parameter)"),
	"power": (f_power, (1e3, 1.5), "U = A r^b"),
	"hill": (f_hill, (5e4, 5.0, 1.5), "U = Umax r^b / (K^b + r^b)"),
	"satexp": (f_satexp, (5e4, 5.0, 1.2), "U = Umax (1 - exp(-(r/r0)^b))"),
	"logquad": (f_logquad, (7.0, 1.5, -0.2), "log U = a + b log r + c (log r)^2"),
}


def fit(name, r, y, p0=None):
	"""Least squares on log U. Returns (params, perr, residuals in log10)."""
	fn, guess, _ = FORMS[name]
	def model(x, *p):
		return np.log(np.clip(fn(x, *p), 1e-9, None))
	p, cov = curve_fit(model, r, np.log(y), p0=p0 or guess, maxfev=200000)
	res = (np.log(y) - model(r, *p)) / np.log(10)
	return p, np.sqrt(np.diag(cov)), res


def cv_by_chain(name, d, n_folds=5, seed=0):
	"""Leave-whole-chains-out error, in log10 units. Frames of a chain are correlated, so a
	random split would measure interpolation between neighbouring frames, not prediction."""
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
			p, _, _ = fit(name, d.rmsd_ref[~te].to_numpy(), d.U_am[~te].to_numpy())
		except RuntimeError:
			continue
		fn = FORMS[name][0]
		pred = np.log(np.clip(fn(d.rmsd_ref[te].to_numpy(), *p), 1e-9, None)) / np.log(10)
		err.append(np.abs(np.log10(d.U_am[te].to_numpy()) - pred))
	return float(np.mean(np.concatenate(err))) if err else float("nan")


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--ladder", default=os.path.join(HERE, "energy_rmsd", "scores.csv"))
	ap.add_argument("--hot", default=os.path.join(HERE, "pten1d5r_study", "hot", "scores.csv"))
	ap.add_argument("--controls", default=os.path.join(HERE, "energy_rmsd", "controls_scores.csv"))
	ap.add_argument("--extra", nargs="*", default=None)
	ap.add_argument("--natural", nargs="*", default=None)
	ap.add_argument("--random", nargs="*", default=None,
		help="NOT fitted; drawn in grey for reference and scored against the fit")
	ap.add_argument("--target", default="rmsd_ref", choices=["rmsd_ref", "rmsd_xtal"])
	ap.add_argument("--converged-only", action="store_true")
	ap.add_argument("--form", default=None, choices=list(FORMS),
		help="force a form instead of taking the best by CV. power has no maximum, so its inverse "
		"is well behaved everywhere, which matters if the fit is restricted to the folded ladder")
	ap.add_argument("--max-T", type=float, default=None,
		help="drop sampled frames hotter than this. T > 64 is where U_am saturates and the curve "
		"stops being invertible, so a fit for the folded ladder should leave them out")
	ap.add_argument("--min-rmsd", type=float, default=0.0,
		help="drop points below this RMSD. Under ~1 A the decode's own noise (0.05-0.17 A) is the "
		"same size as the differences between sequences, so the relation cannot hold there")
	ap.add_argument("--out-dir", default=os.path.join(HERE, "energy_rmsd", "u_of_rmsd"))
	a = ap.parse_args()
	if a.extra is None:
		a.extra = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
			("extra_scores.csv", "extra2_scores.csv", "extra3_scores.csv", "band40_scores.csv"))
			if os.path.isfile(x)]
	if a.natural is None:
		a.natural = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
			("natural_scores.csv", "natural2_scores.csv", "natural3_scores.csv")) if os.path.isfile(x)]
	if a.random is None:
		a.random = sorted(glob.glob(os.path.join(HERE, "energy_rmsd", "matched_random*_scores.csv")))
	os.makedirs(a.out_dir, exist_ok=True)

	s, _, _ = u.load(a)
	if a.converged_only:
		s = s[s.cls == "converged"]
	if a.max_T is not None:
		s = s[s["T"] <= a.max_T]
	s = s.rename(columns={a.target: "rmsd_ref"}) if a.target != "rmsd_ref" else s
	def cat(paths, kind):
		if not paths:
			return pd.DataFrame(columns=["rmsd_ref", "U_am", "Hd", "kind", "group", "T"])
		d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
		d = d[d.frame_id != "reference"].drop_duplicates("frame_id")
		out = pd.DataFrame({"rmsd_ref": d[a.target], "U_am": d.U_am, "Hd": d.Hd})
		out["kind"], out["group"], out["T"] = kind, kind, np.nan
		return out
	nat, rnd = cat(a.natural, "natural"), cat(a.random, "random")
	samp = pd.DataFrame({"rmsd_ref": s.rmsd_ref, "U_am": s.U_am, "Hd": s.Hd, "T": s["T"]})
	samp["kind"], samp["group"] = "sampled", s.label
	d = pd.concat([samp, nat], ignore_index=True)
	d = d[(d.U_am > 0) & (d.rmsd_ref > a.min_rmsd)].reset_index(drop=True)
	print(f"fitting {len(d)} points: {(d.kind == 'sampled').sum()} sampled frames "
		f"(T {samp['T'].min():g}-{samp['T'].max():g}), {(d.kind == 'natural').sum()} homologues; "
		f"{len(rnd)} random mutants held out")
	print(f"x = {a.target}, range {d.rmsd_ref.min():.2f}-{d.rmsd_ref.max():.2f} A; "
		f"U_am {d.U_am.min():.0f}-{d.U_am.max():.0f}")

	rows, fits = [], {}
	for name in FORMS:
		p, perr, res = fit(name, d.rmsd_ref.to_numpy(), d.U_am.to_numpy())
		fits[name] = p
		r2 = 1 - np.var(res * np.log(10)) / np.var(np.log(d.U_am))
		rows.append(dict(form=name, params=", ".join(f"{v:.4g}+-{e:.2g}" for v, e in zip(p, perr)),
			rmse_log10=float(np.sqrt(np.mean(res ** 2))), mae_log10=float(np.mean(np.abs(res))),
			R2_log=float(r2), cv_mae_log10=cv_by_chain(name, d),
			factor=float(10 ** np.sqrt(np.mean(res ** 2)))))
	tab = pd.DataFrame(rows).sort_values("cv_mae_log10")
	pd.set_option("display.width", 220)
	print("\n== fits (errors in log10 U; 'factor' is the typical multiplicative error)")
	print(tab.round(4).to_string(index=False))
	best = a.form or tab.form.iloc[0]
	print(f"\nbest by grouped CV: {best}   {FORMS[best][2]}")
	tab.to_csv(os.path.join(a.out_dir, "fits" + (f"_T{a.max_T:g}" if a.max_T else "") + ".csv"),
		index=False)

	fn, _, _ = FORMS[best]
	p = fits[best]
	for g in (d, rnd):
		g["pred"] = fn(g.rmsd_ref.to_numpy(), *p)
		g["res"] = np.log10(g.U_am / g.pred)
	# f(U_am): the fit read backwards, i.e. the deviation in angstroms the energy predicts. This
	# is the "U = f(U_am)" reparametrisation -- differentiable through U_am, same ordering.
	# The grid starts below the fitted range on purpose: with --min-rmsd the inverse would
	# otherwise clip every cold frame to the cut and show no spread at all. Below the fitted
	# range it is an extrapolation and is marked as such wherever it is used.
	_g = np.linspace(0.1, d.rmsd_ref.max() * 2, 400000)
	_u = fn(_g, *p)
	_m = int(np.argmax(_u))
	for g in (d, rnd):
		g["r_fit"] = np.interp(np.clip(g.U_am, _u[:_m].min(), _u[:_m].max()), _u[:_m], _g[:_m])
	print("\n== residuals of the best fit, log10(U measured / U predicted)")
	by = d.groupby(np.where(d.kind == "natural", "natural", d["T"].map(lambda t: f"T={t:g}")))
	rt = by.agg(n=("res", "size"), median=("res", "median"), iqr=("res", lambda x: x.quantile(.75) - x.quantile(.25)),
		rmsd_lo=("rmsd_ref", "min"), rmsd_hi=("rmsd_ref", "max")).round(3)
	print(rt.to_string())
	rt.to_csv(os.path.join(a.out_dir, "residuals_by_group.csv"))
	if len(rnd):
		print(f"\nheld-out random mutants: median residual {rnd.res.median():+.3f} log10 "
			f"(factor {10 ** rnd.res.median():.2f}), n {len(rnd)} -- they were NOT fitted, so this "
			"says whether the curve is about structure or about the kind of sequence")
		ov = rnd[rnd.rmsd_ref <= float(d.rmsd_ref[d.kind == 'natural'].max())]
		if len(ov):
			print(f"  restricted to the range the homologues cover (<= {d.rmsd_ref[d.kind == 'natural'].max():.1f} A): "
				f"{ov.res.median():+.3f} (factor {10 ** ov.res.median():.2f}), n {len(ov)}")

	# How much the two energies would actually disagree, in the only unit that matters for a
	# Metropolis ratio: the residual divided by the temperature of the chain that produced the
	# frame. A factor-1.4 scatter looks tight on a log axis spanning three decades and is still
	# enormous next to T.
	sm = d[d.kind == "sampled"].copy()
	sm["gap_over_T"] = (sm.U_am - sm.pred).abs() / sm["T"]
	gt = sm.groupby("T").agg(n=("gap_over_T", "size"), U=("U_am", "median"),
		gap=("gap_over_T", "median")).round(1)
	print("\n== |U_am - U_fit| / T per temperature: how many e-folds the Metropolis weight moves "
		"if the energy is replaced by the fit")
	print(gt.to_string())
	gt.to_csv(os.path.join(a.out_dir, "gap_over_T.csv"))

	# Is the homologue anomaly smaller in the TRANSFORMED coordinate? U -> f(U) is monotone, so
	# the homologues' PERCENTILE inside a fixed set cannot move at all; what can move is the
	# distance in units of the ensemble's own spread, which is what a temperature compares
	# against. Measured RMSD is in the table as the third column: it is NOT a function of U_am,
	# so it is the only one of the three that can rescue them.
	print("\n== homologues against the sampled ensemble at matched Hd, in three coordinates "
		"(z = (median_nat - median_samp) / sd_samp)")
	zr = []
	for lo in range(0, 320, 20):
		g = d[(d.kind == "natural") & (d.Hd >= lo) & (d.Hd < lo + 20)]
		ss = d[(d.kind == "sampled") & (d.Hd >= lo) & (d.Hd < lo + 20)]
		if len(g) < 2 or len(ss) < 30:
			continue
		row = dict(Hd=f"{lo}-{lo + 20}", n_nat=len(g), n_samp=len(ss))
		for col, tag in (("U_am", "U"), ("r_fit", "r_fit"), ("rmsd_ref", "r_meas")):
			row[f"{tag}_nat"] = g[col].median()
			row[f"{tag}_samp"] = ss[col].median()
			row[f"z_{tag}"] = (g[col].median() - ss[col].median()) / ss[col].std()
		zr.append(row)
	zt = pd.DataFrame(zr)
	print(zt.round(2).to_string(index=False))
	zt.to_csv(os.path.join(a.out_dir, "typicality_three_coordinates.csv"), index=False)

	# The inverse: the fit read as a calibration of U_am in angstroms. The band is the 16-84%
	# spread of the residuals, carried back through the curve, so it is the honest width of the
	# prediction, not the error on the fitted line.
	gr = np.linspace(max(d.rmsd_ref.min(), 1e-3), d.rmsd_ref.max(), 20000)
	uu = fn(gr, *p)
	lo_r, hi_r = np.quantile(d.res, [.16, .84])
	print("\n== the same fit read backwards: U_am as a reading of the decode's deviation")
	print(f"{'U_am':>8s}  {'RMSD (A)':>9s}  {'68% band':>16s}")
	inv = []
	for uq in (200, 500, 1000, 2000, 5000, 10000, 20000, 30000):
		if not (uu.min() <= uq <= uu.max()):
			continue
		r_hat = float(np.interp(uq, uu, gr))
		r_lo = float(np.interp(uq / 10 ** hi_r, uu, gr))
		r_hi = float(np.interp(uq / 10 ** lo_r, uu, gr))
		inv.append(dict(U_am=uq, rmsd=r_hat, lo=r_lo, hi=r_hi))
		print(f"{uq:>8d}  {r_hat:>9.2f}  {r_lo:>7.2f} - {r_hi:<6.2f}")
	pd.DataFrame(inv).to_csv(os.path.join(a.out_dir, "inverse_calibration.csv"), index=False)

	plt = u.setup()
	# Plot exactly what was fitted: --min-rmsd and --converged-only have already cut `d`.
	ds, dn = d[d.kind == "sampled"], d[d.kind == "natural"]
	cmap, norm = u.t_cmap(sorted(ds["T"].dropna().unique()))
	fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
	grid = np.linspace(d.rmsd_ref.min(), d.rmsd_ref.max(), 400)
	for ax, logx in ((axs[0], False), (axs[1], True)):
		ax.scatter(ds.rmsd_ref, ds.U_am, c=ds["T"], cmap=cmap, norm=norm, s=4, lw=0, alpha=.45)
		ax.scatter(dn.rmsd_ref, dn.U_am, s=45, marker="*", color=GREEN, edgecolors="white", lw=.4,
			label=f"homologues (n {len(dn)})")
		for name in FORMS:
			ax.plot(grid, FORMS[name][0](grid, *fits[name]), lw=2 if name == best else 1,
				ls="-" if name == best else "--", color="#1a1a1a" if name == best else u.MUTED,
				label=f"{name}{' (best)' if name == best else ''}", zorder=5)
		ax.set_yscale("log")
		if logx:
			ax.set_xscale("log")
		ax.set_xlabel(("log " if logx else "") + f"CA RMSD to the reference's own decode (A)")
		ax.set_ylabel("U_am")
		ax.legend(fontsize=6.5, loc="lower right")
	ax = axs[2]
	ax.scatter(ds.rmsd_ref, ds.res, c=ds["T"], cmap=cmap, norm=norm, s=4, lw=0, alpha=.45)
	ax.scatter(dn.rmsd_ref, dn.res, s=45, marker="*", color=GREEN, edgecolors="white", lw=.4)
	if len(rnd):
		ax.scatter(rnd.rmsd_ref, rnd.res, s=5, lw=0, color=u.CONTROL, alpha=.35,
			label="random mutants (not fitted)")
		ax.legend(fontsize=6.5, loc="lower right")
	ax.axhline(0, color=u.MUTED, lw=.8)
	ax.set_xscale("log")
	ax.set_xlabel("log CA RMSD to the reference's own decode (A)")
	ax.set_ylabel("log10( U measured / U predicted )")
	ax.set_ylim(-1, 1)
	fig.suptitle(f"U_am as a function of structural deviation: {FORMS[best][2]}, fitted to "
		f"{len(d)} sampled frames and homologues, no random sequences "
		f"(typical error a factor of {10 ** tab.rmse_log10.iloc[0]:.2f})", x=.01, ha="left", fontsize=9)
	# ---- second figure: the four forms side by side, and the energy read as angstroms -------
	fig2, bx = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
	COLS = {"power": "#b45309", "hill": "#0e7490", "satexp": "#7c3aed", "logquad": "#1a1a1a", "quad": "#15803d"}
	ax = bx[0]
	ax.scatter(ds.rmsd_ref, ds.U_am, c=ds["T"], cmap=cmap, norm=norm, s=4, lw=0, alpha=.35)
	ax.scatter(dn.rmsd_ref, dn.U_am, s=40, marker="*", color=GREEN, edgecolors="white", lw=.4)
	cvs = dict(zip(tab.form, tab.cv_mae_log10))
	for name in FORMS:
		ax.plot(grid, FORMS[name][0](grid, *fits[name]), lw=2.2 if name == best else 1.4,
			color=COLS[name], zorder=5,
			label=f"{name}: CV {cvs[name]:.3f} log10 (x{10 ** cvs[name]:.2f})" + (" *" if name == best else ""))
	ax.set_xscale("log")
	ax.set_yscale("log")
	ax.set_xlabel("CA RMSD to the reference's own decode (A)")
	ax.set_ylabel("U_am")
	ax.set_title("the four forms over the data\n(* = best by leave-chains-out CV)", loc="left", fontsize=8)
	ax.legend(fontsize=6.5, loc="upper left")

	ax = bx[1]
	lim = (0.2, max(d.rmsd_ref.max(), d.r_fit.max()) * 1.05)
	if len(rnd):
		ax.scatter(rnd.rmsd_ref, rnd.r_fit, s=5, lw=0, color=u.CONTROL, alpha=.3,
			label=f"random mutants, not fitted (n {len(rnd)})")
	ax.scatter(ds.rmsd_ref, ds.r_fit, c=ds["T"], cmap=cmap, norm=norm, s=4, lw=0, alpha=.45)
	ax.scatter(dn.rmsd_ref, dn.r_fit, s=40, marker="*", color=GREEN, edgecolors="white", lw=.4,
		label=f"homologues (n {len(dn)})")
	ax.plot(lim, lim, color=u.MUTED, lw=1, ls="--", label="f(U_am) = measured")
	ax.set_xscale("log")
	ax.set_yscale("log")
	ax.set_xlim(*lim)
	ax.set_ylim(*lim)
	ax.set_xlabel("measured CA RMSD to the reference's decode (A)")
	ax.set_ylabel("f(U_am): the energy read as angstroms")
	u_ceiling = float(_u[:_m].max())
	n_ceil = int((ds.U_am > u_ceiling).sum()), int((rnd.U_am > u_ceiling).sum() if len(rnd) else 0)
	ax.set_title(f"the proposed energy against what it predicts\nthe curve tops out at U_am "
		f"{u_ceiling:.0f}: above that there is no inverse ({n_ceil[0]} sampled, {n_ceil[1]} random, "
		"drawn at the ceiling)", loc="left", fontsize=8)
	ax.legend(fontsize=6.5, loc="upper left")

	ax = bx[2]
	for g, col, sz, mk in ((rnd, u.CONTROL, 5, "o"), (dn, GREEN, 40, "*")):
		if len(g):
			ax.scatter(g.rmsd_ref, g.r_fit - g.rmsd_ref, s=sz, lw=0 if mk == "o" else .4, marker=mk,
				color=col, alpha=.3 if mk == "o" else 1, edgecolors="none" if mk == "o" else "white")
	ax.scatter(ds.rmsd_ref, ds.r_fit - ds.rmsd_ref, c=ds["T"], cmap=cmap, norm=norm, s=4, lw=0, alpha=.45)
	ax.axhline(0, color=u.MUTED, lw=.8)
	ax.set_xscale("log")
	ax.set_xlabel("measured CA RMSD (A)")
	ax.set_ylabel("f(U_am) - measured (A)")
	err = (ds.r_fit - ds.rmsd_ref)
	ax.set_title(f"error in angstroms: median {err.median():+.2f}, "
		f"68% within {np.quantile(np.abs(err), .68):.2f} A (sampled frames)", loc="left", fontsize=8)
	ax.set_ylim(-3, 3)
	sm2 = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
	fig2.colorbar(sm2, ax=bx, shrink=.85, pad=.01).set_label("sampler T")
	out2 = os.path.join(a.out_dir, "f_of_uam" + ("_converged" if a.converged_only else "")
		+ (f"_min{a.min_rmsd:g}" if a.min_rmsd else "")
		+ (f"_T{a.max_T:g}" if a.max_T else "") + (f"_{a.form}" if a.form else "") + ".png")
	fig2.savefig(out2, dpi=200)
	print(f"\nSaved -> {out2}")
	ea = pd.DataFrame({"T": ds["T"], "err": ds.r_fit - ds.rmsd_ref}).groupby("T").agg(
		n=("err", "size"), median_A=("err", "median"),
		p16=("err", lambda x: x.quantile(.16)), p84=("err", lambda x: x.quantile(.84))).round(3)
	print("\n== f(U_am) - measured RMSD, in angstroms, per temperature")
	print(ea.to_string())
	ea.to_csv(os.path.join(a.out_dir, "f_of_uam_error_A.csv"))
	for lab, g in (("homologues", dn), ("random mutants (not fitted)", rnd)):
		if len(g):
			e = g.r_fit - g.rmsd_ref
			print(f"  {lab}: median {e.median():+.2f} A, 68% within {np.quantile(np.abs(e), .68):.2f} A")

	out = os.path.join(a.out_dir, f"u_of_{a.target}" + ("_converged" if a.converged_only else "")
		+ (f"_min{a.min_rmsd:g}" if a.min_rmsd else "")
		+ (f"_T{a.max_T:g}" if a.max_T else "") + ".png")
	fig.savefig(out, dpi=200)
	print(f"\nSaved -> {out}\ntables -> {a.out_dir}")


if __name__ == "__main__":
	main()
