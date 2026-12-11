"""
Does the fit chosen on the folded ladder survive in the extended space?

Marco's worry of 2026-12-11: the log-quadratic form is the better fit when the hot
temperatures are in the training set, and if we are going to sample an energy that reads
U_am as a structural deviation, we will spend time at large r -- so a form that is good
there should win, even if it is slightly worse on the folded part.

That is an EXTRAPOLATION question, and the fits in fit_u_of_rmsd.py do not answer it,
because each one is scored on the range it was fitted on. Here every form is fitted on
T <= 64 + the homologues ONLY, and then scored on the held-out hot frames (T >= 96), which
is exactly the extended space the sampler would visit. The reverse direction is reported
too: fitted on all T, scored on the folded ladder alone, i.e. what including the hot frames
costs where the chains actually live now.

  cd softmax/monte_carlo && python -u extrapolate_u_of_rmsd.py --hot pten1d5r_study/hot/scores_1dec.csv

Errors are in log10 U (0.3 = a factor of 2) and, for the inverse, in angstroms.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_u_of_rmsd as F  # noqa: E402
import uam_vs_rmsd as u  # noqa: E402

SPLIT = 64.0
BINS = [0.0, 0.6, 1.0, 1.5, 2.5, 4.0, 7.0, 12.0, 20.0, 40.0]


def inverse(fn, p, U, rmax):
	"""f(U_am): the fit read backwards, in angstroms. Returns NaN past the maximum."""
	g = np.linspace(0.05, rmax * 2.0, 400000)
	y = fn(g, *p)
	m = int(np.argmax(y))
	g, y = g[:m + 1], y[:m + 1]
	out = np.interp(U, y, g, left=g[0], right=np.nan)
	return np.where((U > y.max()) | (U < y.min()), np.nan, out)


def main():
	ap = F.argparse.ArgumentParser(description=__doc__,
		formatter_class=F.argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--ladder", default=os.path.join(HERE, "energy_rmsd", "scores.csv"))
	ap.add_argument("--hot", default=os.path.join(HERE, "pten1d5r_study", "hot", "scores.csv"))
	ap.add_argument("--controls", default=os.path.join(HERE, "energy_rmsd", "controls_scores.csv"))
	ap.add_argument("--extra", nargs="*", default=None)
	ap.add_argument("--natural", nargs="*", default=None)
	ap.add_argument("--random", nargs="*", default=None)
	ap.add_argument("--target", default="rmsd_ref", choices=["rmsd_ref", "rmsd_xtal"])
	ap.add_argument("--converged-only", action="store_true")
	ap.add_argument("--min-rmsd", type=float, default=0.0)
	ap.add_argument("--max-T", type=float, default=None)  # accepted and ignored; the split is fixed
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
		a.random = sorted(F.glob.glob(os.path.join(HERE, "energy_rmsd", "matched_random*_scores.csv")))
	os.makedirs(a.out_dir, exist_ok=True)

	s, _, _ = u.load(a)
	nat = pd.concat([pd.read_csv(p) for p in a.natural], ignore_index=True)
	nat = nat[nat.frame_id != "reference"].drop_duplicates("frame_id")
	d = pd.concat([
		pd.DataFrame({"rmsd_ref": s[a.target], "U_am": s.U_am, "T": s["T"], "kind": "sampled",
			"group": s.label}),
		pd.DataFrame({"rmsd_ref": nat[a.target], "U_am": nat.U_am, "T": np.nan,
			"kind": "natural", "group": "natural"}),
	], ignore_index=True)
	d = d[(d.U_am > 0) & (d.rmsd_ref > a.min_rmsd)].reset_index(drop=True)
	cold = d[(d.kind == "natural") | (d["T"] <= SPLIT)]
	hot = d[(d.kind == "sampled") & (d["T"] > SPLIT)]
	print(f"train on T <= {SPLIT:g} + homologues: {len(cold)} points, r "
		f"{cold.rmsd_ref.min():.2f}-{cold.rmsd_ref.max():.2f} A, U {cold.U_am.min():.0f}-{cold.U_am.max():.0f}")
	print(f"held out, the extended space: {len(hot)} frames at T "
		f"{hot['T'].min():g}-{hot['T'].max():g}, r {hot.rmsd_ref.min():.2f}-{hot.rmsd_ref.max():.2f} A, "
		f"U {hot.U_am.min():.0f}-{hot.U_am.max():.0f}")

	rows, preds = [], {}
	for name, (fn, p0, desc) in F.FORMS.items():
		p, _, _ = F.fit(name, cold.rmsd_ref.to_numpy(), cold.U_am.to_numpy())
		for tag, g in (("train", cold), ("test", hot)):
			res = np.log10(g.U_am.to_numpy() / fn(g.rmsd_ref.to_numpy(), *p))
			rf = inverse(fn, p, g.U_am.to_numpy(), cold.rmsd_ref.max())
			err_A = rf - g.rmsd_ref.to_numpy()
			rows.append(dict(form=name, set=tag, n=len(g),
				mae_log10=float(np.mean(np.abs(res))), bias_log10=float(np.median(res)),
				factor=float(10 ** np.mean(np.abs(res))),
				frac_no_inverse=float(np.mean(~np.isfinite(rf))),
				bias_A=float(np.nanmedian(err_A)), mae_A=float(np.nanmean(np.abs(err_A)))))
		preds[name] = (fn, p)
	t = pd.DataFrame(rows)
	pd.set_option("display.width", 240)
	print("\n== every form fitted on T <= 64 + homologues, then scored on the held-out hot frames")
	print(t.round(4).to_string(index=False))
	t.to_csv(os.path.join(a.out_dir, "extrapolation.csv"), index=False)

	print("\n== the same, error in log10 U by RMSD band (the fit never saw r above "
		f"{cold.rmsd_ref.max():.2f} A)")
	lab = pd.cut(d.rmsd_ref, BINS)
	out = {}
	for name, (fn, p) in preds.items():
		res = np.log10(d.U_am.to_numpy() / fn(d.rmsd_ref.to_numpy(), *p))
		out[name] = pd.Series(np.abs(res)).groupby(lab).median()
	band = pd.DataFrame(out)
	band["n"] = pd.Series(np.ones(len(d))).groupby(lab).sum().astype(int)
	print(band.round(3).to_string())
	band.to_csv(os.path.join(a.out_dir, "extrapolation_by_band.csv"))

	print("\n== the other direction: fitted on ALL T, scored on the folded ladder alone")
	rows = []
	for name, (fn, p0, desc) in F.FORMS.items():
		p, _, _ = F.fit(name, d.rmsd_ref.to_numpy(), d.U_am.to_numpy())
		for tag, g in (("folded", cold), ("hot", hot)):
			res = np.log10(g.U_am.to_numpy() / fn(g.rmsd_ref.to_numpy(), *p))
			rf = inverse(fn, p, g.U_am.to_numpy(), d.rmsd_ref.max())
			err_A = rf - g.rmsd_ref.to_numpy()
			rows.append(dict(form=name, set=tag, n=len(g), mae_log10=float(np.mean(np.abs(res))),
				bias_log10=float(np.median(res)), bias_A=float(np.nanmedian(err_A)),
				mae_A=float(np.nanmean(np.abs(err_A))),
				frac_no_inverse=float(np.mean(~np.isfinite(rf)))))
	t2 = pd.DataFrame(rows)
	print(t2.round(4).to_string(index=False))
	t2.to_csv(os.path.join(a.out_dir, "extrapolation_allT.csv"), index=False)
	print(f"\ntables -> {a.out_dir}")


if __name__ == "__main__":
	main()
