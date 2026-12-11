"""
What the U_ce pilot chains did: acceptance, energy drift, how fast they leave the reference,
and the cost per move -- beside the U_am ladder's own numbers at the same temperature.

  cd softmax/monte_carlo && python -u uce_pilot_report.py

Reads every run directory under --root (default pten1d5r_study/uce_pilot) that has a data.dat,
so it also works while the pilot is still running.

Why these columns. With lambda_am = 0 the sampled measure is exp(-lambda_ce*U_ce/T), so
lambda_ce and T only ever appear as lambda_ce/T in the Metropolis ratio -- but NOT in the
proposal, whose drift is dt^2/2 * grad(U) and whose noise is dt*sqrt(T). So scanning T at a
fixed lambda_ce changes both the acceptance and how informed the move is, exactly as on the
U_am ladder. lambda_ce = 1e3 is the scale that makes one substitution cost about what it
costs under U_am (median dU_ce 0.032 nats, median dU_am ~32), so these T values mean roughly
the same thing as the ladder's.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# Cumulative acceptance of the U_am ladder's reference chains (equil_ref/T*/chain0,
# read off data_acc.dat.gz on 2026-12-11). The pilot is readable only against these.
UAM_ACC = {1.0: 0.011, 1.5: 0.028, 2.0: 0.050, 4.0: 0.125, 8.0: 0.212, 16.0: 0.295}
# Equilibrium Hd of the same chains, for "has this chain got anywhere".
UAM_HD = {1.0: 19, 1.5: 48, 2.0: 80, 3.0: 130, 4.0: 165, 6.0: 200, 8.0: 220, 16.0: 250}


def read_run(d):
	path = os.path.join(d, "data.dat")
	if not os.path.isfile(path):
		path += ".gz"
	if not os.path.isfile(path):
		return None
	t = pd.read_csv(path, sep="\t", comment="#")
	pars = {}
	for line in open(os.path.join(d, "pars.txt")):
		p = line.split()
		if len(p) == 2 and not line.startswith("#"):
			pars[p[0]] = p[1]
	info = {}
	ip = os.path.join(d, "run_info.txt")
	if os.path.isfile(ip):
		for line in open(ip):
			p = line.split()
			if len(p) == 2 and not line.startswith("#"):
				info[p[0]] = p[1]
	return t, pars, info


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--root", default=os.path.join(HERE, "pten1d5r_study", "uce_pilot"))
	a = ap.parse_args()
	dirs = sorted(d for d in glob.glob(os.path.join(a.root, "*")) if os.path.isdir(d))
	if not dirs:
		raise SystemExit(f"no run directory under {a.root}")
	rows = []
	for d in dirs:
		r = read_run(d)
		if r is None:
			print(f"[skip] {os.path.basename(d)}: no data.dat yet")
			continue
		t, pars, info = r
		T, lam_ce = float(pars["T"]), float(pars.get("lambda_structure_ce", 0))
		half = t[t.move >= t.move.max() / 2]
		dU = t.dU[t.move > 0]
		acc = t.accepted[t.move > 0]
		sec = float(info.get("wall_total_s", "nan")) / max(t.move.max(), 1)
		rows.append(dict(
			run=os.path.basename(d), T=T, lam_ce=lam_ce, lam_am=float(pars.get("lambda_am", 1)),
			dt=float(pars["dt"]), moves=int(t.move.max()),
			acc=float(acc.mean()), acc_2nd_half=float(half.accepted[half.move > 0].mean()),
			uam_acc=UAM_ACC.get(T, np.nan),
			med_dU=float(dU.median()), med_dU_acc=float(dU[acc == 1].median()) if acc.sum() else np.nan,
			U_ce_0=float(t.U_structure_ce.iloc[0]), U_ce_end=float(t.U_structure_ce.iloc[-1]),
			Hd_end=int(t.Hd_to_ref.iloc[-1]),
			# Mean Hd over the third and the fourth quarter of the run: equal values mean the
			# chain has stopped walking away from the reference, which is what decides whether
			# its equilibrium Hd overlaps the natural homologues (Hd 2-175).
			Hd_q3=float(t.Hd_to_ref[(t.move > t.move.max() / 2) & (t.move <= 3 * t.move.max() / 4)].mean()),
			Hd_q4=float(t.Hd_to_ref[t.move > 3 * t.move.max() / 4].mean()),
			Hd_per_1k=float((t.Hd_to_ref.iloc[-1] - t.Hd_to_ref.iloc[0]) / max(t.move.max(), 1) * 1000),
			uam_Hd_eq=UAM_HD.get(T, np.nan), s_per_move=sec))
	w = pd.DataFrame(rows).sort_values(["lam_ce", "T", "dt"])
	pd.set_option("display.width", 240)
	print(w.round(4).to_string(index=False))
	print("""
  acc / acc_2nd_half  acceptance, whole run and second half (the first moves are from the
                      reference, where every substitution is uphill, so the second half is
                      the one to compare)
  uam_acc             what the U_am ladder's reference chain does at this T
  med_dU              median lambda-weighted dU of a PROPOSAL; med_dU_acc, of an accepted one
  Hd_q3 / Hd_q4       mean Hd in the third and fourth quarter: equal means the chain has
                      settled, still climbing means it has not
  Hd_per_1k           substitutions gained per 1000 moves -- a pilot cannot equilibrate, so
                      this and the acceptance are what choose T, not Hd_end
  uam_Hd_eq           where the U_am chain at this T ends up, for scale""")
	good = w[(w.lam_am == 0) & (w.acc_2nd_half.between(0.05, 0.30))]
	if len(good):
		pick = good.iloc[(good.Hd_per_1k).argmax()]
		print(f"\nSuggested production temperature: T = {pick['T']:g} (acceptance {pick['acc_2nd_half']:.3f}, "
			f"{pick['Hd_per_1k']:.2f} substitutions per 1000 moves, {pick['s_per_move']:.3f} s/move).")
		print(f"  PROD_T={pick['T']:g} bash astaroth_uce.sh")
	else:
		print("\nNo pilot run has a second-half acceptance in 0.05-0.30. If every run is BELOW that, "
			"the proposal is too bold for this energy: re-run the pilot with DT_FACTORS='0.3 0.1'. "
			"If every run is ABOVE it, raise LAM_CE (the energy is too flat to reject anything).")


if __name__ == "__main__":
	main()
