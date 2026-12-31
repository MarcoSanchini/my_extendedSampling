"""The thermodynamics of the sampled ensemble: <U>(T), the heat capacity C(T), and the entropy.

Zambon's analysis read as a thermodynamics, done on the chains we already have -- no GPU, no
resampling. Two independent estimates of the same quantity, which is the point of the figure:

  FLUCTUATION   C(T) = Var(U) / T^2, from one chain's own equilibrium window. Needs the
                variance to be sampled, so its error bar is sqrt(2 / N_eff) of itself and it
                is useless where N_eff is a handful.
  DERIVATIVE    C(T) = d<U>/dT, a finite difference between neighbouring temperatures. Needs
                no variance, but it is a secant over a wide interval at the ends of the grid
                and it smooths any peak.

They agree only at equilibrium, so the comparison is itself a convergence test: the 2026-11-18
ladder read 360 against 377 at T=2 while two chains of the SAME temperature disagreed 436 vs
283, which is why the derivative was quoted then.

Units. On the U_am ladder U is U_am and T is in U_am units, so C is dimensionless and extensive
in the chain; it is reported PER RESIDUE (L = 324). On the g(U_am) sweep the energy is a length
and T_f is a length, so C_f = Var(U)/T_f^2 is again dimensionless -- it is the heat capacity of
the SAME ensemble read in the mapped coordinate, and the two curves are not the same function
of their own temperature. The entropy difference S(T2) - S(T1) = int C dlnT uses whichever
pair of columns it is given.

Usage, all CPU, from softmax/monte_carlo:
    python -u heat_capacity.py --out-dir ../docs/figures/thermo            # the U_am ladder
    python -u heat_capacity.py --roots pten1d5r_study/logrev --map logrev \\
        --out-dir ../docs/figures/logrev/after_sampling --tag logrev
"""
import argparse
import glob
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
L_DEFAULT = 324
LADDER_ROOTS = ["pten1d5r_study/equil", "pten1d5r_study/equil_ref", "pten1d5r_study/alt_ref",
	"pten1d5r_study/warm", "pten1d5r_study/hot"]
INK, COOL, WARM, GREY = "#1f2937", "#2563eb", "#c2622d", "#9ca3af"


def chains(roots):
	"""(T, label, run dir) for every chain under the roots, named <root>/T<value>/<chain>."""
	out = []
	for root in roots:
		for tdir in sorted(glob.glob(os.path.join(HERE, root, "T*"))):
			base = os.path.basename(tdir)
			try:
				T = float(base[1:])
			except ValueError:
				continue
			for run in sorted(glob.glob(os.path.join(tdir, "*"))):
				if not os.path.isdir(run):
					continue
				if any(os.path.isfile(os.path.join(run, n))
						for n in ("data.dat", "data.dat.gz", "data_acc.dat.gz")):
					out.append((T, f"{os.path.basename(root)}/{base}/{os.path.basename(run)}", run))
	return sorted(out)


def start_of(run):
	"""What a chain was started from, out of its own start.txt."""
	p = os.path.join(run, "start.txt")
	if not os.path.isfile(p):
		return "unknown"
	for line in open(p):
		if line.startswith("# start:"):
			return line.split(":", 1)[1].strip()
	return "unknown"


def table(roots, min_eq, k_tau, length, keep_random=False):
	"""Every chain's equilibrium window, with the variance that the heat capacity needs.

	RANDOM-STARTED CHAINS ARE EXCLUDED BY DEFAULT, and they must be: below T = 316 the random
	start is a frozen glass at U_am ~ 44000 that never comes down (hot_sweep, 2026-12-01), so
	it has a tiny standard error about a value that is not the equilibrium one and it hijacks
	any inverse-variance average. With them in, this table read <U> = 1609 at T = 4 against the
	ladder's own 995, and T = 5 came out COLDER than T = 4.
	"""
	from hot_sweep import plateau
	rows = []
	for T, label, run in chains(roots):
		start = start_of(run)
		if start.startswith("random") and not keep_random:
			continue
		p = plateau(run, min_eq, k_tau)
		if p is None or p["post"] < 50:
			continue
		var = p["U_sd"] ** 2
		c = var / (T * T) / length
		rows.append(dict(T=T, label=label, start=start, moves=p["moves"], post=p["post"], tau_U=p["tau_U"],
			N_eff=p["N_eff"], equilibrated=p["ok"], U=p["U"], U_se=p["U_se"], U_sd=p["U_sd"],
			Hd=p["Hd"], acc=p["acc"], C_fluct=c,
			# Var of a variance is 2 Var^2 / N_eff for a Gaussian: the relative error on C
			C_fluct_err=c * math.sqrt(2.0 / max(p["N_eff"], 1.0))))
	return pd.DataFrame(rows).sort_values(["T", "label"]).reset_index(drop=True)


def per_T(d, length):
	"""One row per temperature: the inverse-variance mean of <U> over that T's chains, and the
	derivative heat capacity from the neighbouring temperatures."""
	g = []
	for T, all_s in d.groupby("T"):
		# a chain that has not reached its plateau is not a sample of the equilibrium U, and
		# its variance is the approach, not the fluctuation
		s = all_s[all_s.equilibrated] if all_s.equilibrated.any() else all_s
		w = 1.0 / np.clip(s.U_se.to_numpy(), 1e-12, None) ** 2
		g.append(dict(T=T, n_chains=len(s), n_dropped=len(all_s) - len(s), U=float((s.U * w).sum() / w.sum()),
			U_se=float(1.0 / math.sqrt(w.sum())),
			C_fluct=float(s.C_fluct.mean()), C_fluct_err=float(s.C_fluct_err.mean() / math.sqrt(len(s))),
			C_spread=float(s.C_fluct.max() - s.C_fluct.min()) if len(s) > 1 else float("nan"),
			any_eq=bool(all_s.equilibrated.any())))
	g = pd.DataFrame(g).sort_values("T").reset_index(drop=True)
	# central difference in T, reported at the temperature itself (unequal spacing handled by
	# fitting <U> locally in log T, which is how the grid is spaced)
	x, y = np.log(g["T"].to_numpy()), g["U"].to_numpy()
	se = g["U_se"].to_numpy()
	T = g["T"].to_numpy()
	dU = np.full(len(g), np.nan)
	err = np.full(len(g), np.nan)
	onesided = np.zeros(len(g), dtype=bool)
	for i in range(len(g)):
		lo, hi = max(i - 1, 0), min(i + 1, len(g) - 1)
		if hi > lo:
			dU[i] = (y[hi] - y[lo]) / (x[hi] - x[lo]) / T[i]   # d<U>/dT
			# the two means are independent, so the secant's error is theirs in quadrature.
			# It is the STATISTICAL error only: the secant also carries a truncation error of
			# order (dlnT)^2 U''' , which is what smooths a narrow peak and which no error bar
			# of this kind can show.
			err[i] = math.sqrt(se[hi] ** 2 + se[lo] ** 2) / abs(x[hi] - x[lo]) / T[i]
			onesided[i] = (lo == i) or (hi == i)
	g["C_deriv"] = dU / length
	g["C_deriv_err"] = err / length
	g["C_deriv_onesided"] = onesided
	return g


def figure(d, g, path, tag, tlabel, clabel):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
	eq = d[d.equilibrated]
	ax[0].errorbar(g["T"], g["U"], yerr=g["U_se"], fmt="o-", color=INK, ms=4, lw=1.4)
	ax[0].set_ylabel(f"$\\langle U \\rangle$ {clabel}", fontsize=9)
	ax[0].set_yscale("log")
	ax[0].set_title("The caloric curve", fontsize=10)

	ax[1].errorbar(g["T"], g["C_fluct"], yerr=g["C_fluct_err"], fmt="o", color=COOL, ms=4,
		lw=1.1, label="$\\mathrm{Var}(U)/T^2$, one chain")
	ax[1].errorbar(g["T"], g["C_deriv"], yerr=g["C_deriv_err"], fmt="s--", color=WARM, ms=4,
		lw=1.4, label="$d\\langle U\\rangle/dT$ (one-sided at the two ends)")
	ax[1].set_ylabel("$C$ per residue", fontsize=9)
	ax[1].set_yscale("log")
	ax[1].legend(fontsize=8)
	ax[1].set_title("The heat capacity, two ways", fontsize=10)

	# the entropy, integrated from the derivative curve: S(T) - S(T_min) = int C dlnT
	# dS = C dT / T = C dln T. Multiplying C by T first would integrate dU instead, which
	# comes out in the hundreds of nats per residue -- 45x the ln 20 ceiling, and the sign
	# that the wrong differential was used.
	m = np.isfinite(g["C_deriv"].to_numpy())
	x, c = np.log(g["T"].to_numpy()[m]), g["C_deriv"].to_numpy()[m]
	S = np.concatenate([[0.0], np.cumsum(np.diff(x) * 0.5 * (c[1:] + c[:-1]))])
	ax[2].plot(g["T"].to_numpy()[m], S, "o-", color=INK, ms=4, lw=1.4)
	ax[2].axhline(math.log(20), color=GREY, lw=1, ls=":")
	ax[2].annotate("$\\ln 20 = 3.0$: a free chain, counted from the reference",
		xy=(0.03, 0.92), xycoords="axes fraction", fontsize=8, color="#4b5563")
	ax[2].set_ylim(top=max(3.3, float(S.max()) * 1.15))
	ax[2].set_ylabel("$S(T) - S(T_{\\min})$ per residue (nats)", fontsize=9)
	ax[2].set_title("The entropy it buys", fontsize=10)

	for z in ax:
		z.set_xscale("log")
		z.set_xlabel(tlabel, fontsize=9)
		z.grid(alpha=0.25, lw=0.5)
		z.tick_params(labelsize=8)
	fig.suptitle(f"Thermodynamics of the sampled ensemble ({tag}): {len(eq)} equilibrated chains "
		f"of {len(d)}, {g['T'].min():g} to {g['T'].max():g}", fontsize=10.5)
	fig.tight_layout()
	fig.savefig(path, dpi=150, bbox_inches="tight")
	print(f"wrote {path}")


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--roots", nargs="*", default=LADDER_ROOTS)
	ap.add_argument("--map", default="none", choices=["none", "logrev"])
	ap.add_argument("--out-dir", default="../docs/figures/thermo")
	ap.add_argument("--tag", default="uam")
	ap.add_argument("--length", type=int, default=L_DEFAULT)
	ap.add_argument("--keep-random", action="store_true",
		help="keep random-started chains; they are not equilibrium below T ~ 316")
	ap.add_argument("--min-eq", type=int, default=1000)
	ap.add_argument("--k-tau", type=float, default=20.0)
	a = ap.parse_args()

	d = table(a.roots, a.min_eq, a.k_tau, a.length, a.keep_random)
	if d.empty:
		print("no chains found")
		return
	g = per_T(d, a.length)
	out = os.path.join(HERE, a.out_dir)
	os.makedirs(out, exist_ok=True)
	d.to_csv(os.path.join(out, f"heat_capacity_chains_{a.tag}.csv"), index=False)
	g.to_csv(os.path.join(out, f"heat_capacity_{a.tag}.csv"), index=False)

	print(f"\n{'T':>8s} {'chains':>6s} {'<U>':>10s} {'s.e.':>8s} {'C fluct':>9s} {'+-':>8s} "
		f"{'spread':>8s} {'C deriv':>9s}  eq")
	for _, r in g.iterrows():
		print(f"{r['T']:8g} {int(r['n_chains']):6d} {r['U']:10.3f} {r['U_se']:8.3f} "
			f"{r['C_fluct']:9.3f} {r['C_fluct_err']:8.3f} "
			f"{r['C_spread']:8.3f} {r['C_deriv']:9.3f}  {'yes' if r['any_eq'] else 'NO'}")
	pk = g.loc[g.C_deriv.idxmax()] if g.C_deriv.notna().any() else None
	if pk is not None:
		print(f"\npeak of d<U>/dT at T = {pk['T']:g} (C = {pk['C_deriv']:.3f} per residue)")
	tl = "$T_f$ (A)" if a.map == "logrev" else "$T$ (the ladder's units)"
	cl = "(A)" if a.map == "logrev" else "($U_{am}$)"
	figure(d, g, os.path.join(out, f"heat_capacity_{a.tag}.png"), a.tag, tl, cl)


if __name__ == "__main__":
	main()
