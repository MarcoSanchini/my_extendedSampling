"""Which direction should the fit go: U_am = f(r) inverted, or r = g(U_am) fitted directly?

Marco asked on 2026-12-14. The energy we sample is a predicted DEVIATION, so the quantity whose
error matters is r, not U_am. A least-squares fit of log U on log r minimises the error in U and
its inverse inherits that choice; regressing the other way minimises the error in r. With
scatter present the two are NOT the same curve -- E[r | U] is not f^{-1}(E[U | r]) -- and the
difference goes the way of regression to the mean, which is exactly the sign of the bias the
decode found.

This fits both on the same training set and scores them on the 800 PRODUCTION frames, which no
fit has seen: energy_rmsd/logquad_scores.csv, where rmsd_ref is a measured decode.

    python -u fit_r_of_uam.py --hot pten1d5r_study/hot/scores_1dec.csv \
        --ladder energy_rmsd/scores_1dec.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
import uam_vs_rmsd as u  # noqa: E402


def forward_logquad(lr, a, b, c):
	"""ln U as a quadratic in ln r -- the fit of 2026-12-11."""
	return a + b * lr + c * lr * lr


def invert_forward(U, a, b, c, r_cap=25.0, u_floor=1.0):
	"""r = f(U) on the increasing branch, continued linearly above r_cap. Mirrors
	utils.energies.map_U_am_logquad so the two directions are compared like for like."""
	lr_cap = np.log(r_cap)
	U_cap = np.exp(a + b * lr_cap + c * lr_cap ** 2)
	slope = U_cap and r_cap / (U_cap * np.sqrt(max(b * b + 4 * c * (np.log(U_cap) - a), 1e-30)))
	U = np.clip(np.asarray(U, float), u_floor, None)
	disc = b * b + 4 * c * (np.log(np.where(U < U_cap, U, u_floor)) - a)
	r_in = np.exp((-b + np.sqrt(np.clip(disc, 0, None))) / (2 * c))
	return np.where(U < U_cap, r_in, r_cap + slope * (U - U_cap))


def reverse_logquad(lU, p, q, s):
	"""ln r as a quadratic in ln U -- the direct fit, fitted here."""
	return p + q * lU + s * lU * lU


def training_set(a):
	s, _, _ = u.load(a)
	nat = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
		("natural_scores.csv", "natural2_scores.csv", "natural3_scores.csv")) if os.path.isfile(x)]
	d = pd.concat([pd.read_csv(p) for p in nat], ignore_index=True) if nat else pd.DataFrame()
	d = d[d.frame_id != "reference"].drop_duplicates("frame_id")
	out = pd.concat([
		pd.DataFrame({"rmsd_ref": s.rmsd_ref, "U_am": s.U_am, "kind": "sampled"}),
		pd.DataFrame({"rmsd_ref": d.rmsd_ref, "U_am": d.U_am, "kind": "natural"}),
	], ignore_index=True)
	return out[(out.U_am > 0) & (out.rmsd_ref > 0)].reset_index(drop=True)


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
	ap.add_argument("--held-out", default=os.path.join(HERE, "energy_rmsd", "logquad_scores.csv"),
		help="production frames with a MEASURED decode; no fit has seen them")
	ap.add_argument("--out", default=os.path.join(HERE, "energy_rmsd", "u_of_rmsd", "direction.csv"))
	a = ap.parse_args()
	if a.extra is None:
		a.extra = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
			("extra_scores.csv", "extra2_scores.csv", "extra3_scores.csv", "band40_scores.csv"))
			if os.path.isfile(x)]
	if a.random is None:
		a.random = sorted(glob.glob(os.path.join(HERE, "energy_rmsd", "matched_random*_scores.csv")))

	d = training_set(a)
	lr, lU = np.log(d.rmsd_ref.to_numpy()), np.log(d.U_am.to_numpy())
	print(f"training on {len(d)} points ({(d.kind=='sampled').sum()} sampled, "
		f"{(d.kind=='natural').sum()} homologues), r {d.rmsd_ref.min():.2f}-{d.rmsd_ref.max():.2f} A")

	fwd = np.polyfit(lr, lU, 2)[::-1]              # a + b lr + c lr^2
	rev = np.polyfit(lU, lr, 2)[::-1]              # p + q lU + s lU^2
	print(f"forward  ln U = {fwd[0]:.4f} + {fwd[1]:.4f} ln r + {fwd[2]:.4f} ln^2 r   (in use)")
	print(f"reverse  ln r = {rev[0]:.4f} + {rev[1]:.4f} ln U + {rev[2]:.4f} ln^2 U   (direct)")

	# in-sample error in r, which is the quantity the sampler uses
	pred_f = invert_forward(d.U_am.to_numpy(), *fwd)
	pred_r = np.exp(reverse_logquad(lU, *rev))
	for nm, p in (("forward inverted", pred_f), ("reverse direct", pred_r)):
		e = p - d.rmsd_ref.to_numpy()
		print(f"  in-sample {nm:17s} bias {e.mean():+.3f} A   mean|e| {np.abs(e).mean():.3f} A   "
			f"median ratio {np.median(p/d.rmsd_ref.to_numpy()):.3f}")

	if not os.path.isfile(a.held_out):
		print(f"\n{a.held_out} missing: skipping the held-out test."); return
	h = pd.read_csv(a.held_out)
	h = h[(h.label != "reference") & h.U_am_calc.notna()]
	print(f"\n== held out: {len(h)} production frames with a recomputed U_am and a measured decode")
	rows = []
	for nm, p in (("forward inverted", invert_forward(h.U_am_calc.to_numpy(), *fwd)),
			("reverse direct", np.exp(reverse_logquad(np.log(h.U_am_calc.to_numpy()), *rev)))):
		e = p - h.rmsd_ref.to_numpy()
		rows.append(dict(direction=nm, n=len(h), bias_A=e.mean(), mean_abs_A=np.abs(e).mean(),
			median_ratio=float(np.median(p / h.rmsd_ref.to_numpy()))))
		print(f"  {nm:17s} predicted {p.mean():6.3f} A   decoded {h.rmsd_ref.mean():6.3f} A   "
			f"bias {e.mean():+.3f}   mean|e| {np.abs(e).mean():.3f}")
	os.makedirs(os.path.dirname(a.out), exist_ok=True)
	pd.DataFrame(rows).to_csv(a.out, index=False)
	print(f"-> {a.out}")


if __name__ == "__main__":
	main()
