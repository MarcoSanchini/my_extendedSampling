"""The multiple-histogram method (Ferrenberg and Swendsen 1989) on the sampled ladder.

Marco asked on 2026-12-31 what Zambon's "multiple-histogram algorithm" is and whether we can
use it here. It is the standard way to get a CONTINUOUS <E>(T) and C(T) out of simulations run
at a handful of temperatures. Each run at T_k gives a histogram of the energy; because every
run samples the SAME density of states Omega(E), only reweighted, the histograms can be
combined into one estimate of Omega(E), and every thermodynamic quantity then follows at ANY
temperature, including ones never simulated:

    Omega(E) = sum_k n_k(E) / sum_k N_k exp(f_k - E / T_k),      exp(-f_k) = sum_E Omega(E) e^{-E/T_k}

solved self-consistently for the free energies f_k. The weights are the maximum-likelihood
ones, which is the whole content of the 1989 paper (the 1988 single-histogram paper is the
special case K = 1).

    <E>(T) = sum_E E Omega(E) e^{-E/T} / sum_E Omega(E) e^{-E/T},   C(T) = Var_T(E) / T^2

THE CATCH, AND IT IS THE ANSWER TO "CAN WE USE IT": the method needs NEIGHBOURING HISTOGRAMS
TO OVERLAP. Where two adjacent temperatures share no energies, nothing ties their f_k
together and the density of states is only determined up to an arbitrary constant on each
side of the gap, so C(T) across the gap is noise. This script therefore always prints the
overlap diagnostic first and refuses to quote a temperature range whose bracketing histograms
do not overlap. Our ladder is sparse in exactly this sense (L = 324 makes the histograms
narrow in relative terms, where Zambon's N = 56 does not), so read the overlap table before
the curve.

Samples are CORRELATED, so each run enters with N_k^eff = n_k / (2 tau_U + 1) rather than its
raw length: a chain of 300000 moves with tau_U = 5000 is worth about 30 independent draws, and
using 300000 would make the combined estimate look far more certain than it is.

Usage, all CPU, from softmax/monte_carlo:
    python -u wham.py --out-dir ../docs/figures/thermo                     # the U_am ladder
    python -u wham.py --roots pten1d5r_study/logrev --map logrev --tag logrev \\
        --out-dir ../docs/figures/logrev/after_sampling
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

import heat_capacity as HC

HERE = os.path.dirname(os.path.abspath(__file__))
INK, COOL, WARM, GREY = "#1f2937", "#2563eb", "#c2622d", "#9ca3af"


def samples(roots, min_eq, k_tau, keep_random=False):
	"""(T, U series over the equilibrium window, tau_U) for every usable chain."""
	from analyze_nsites import data_file, read_data
	from hot_sweep import plateau
	out = []
	for T, label, run in HC.chains(roots):
		if HC.start_of(run).startswith("random") and not keep_random:
			continue
		p = plateau(run, min_eq, k_tau)
		if p is None or p["post"] < 50:
			continue
		d = read_data(data_file(run))
		U = np.asarray(d["U"], float)
		# plateau() reports the cut as a move number; the series is one row per move
		cut = len(U) - int(p["post"]) if int(p["post"]) <= len(U) else 0
		out.append(dict(T=float(T), label=label, U=U[cut:], tau=float(p["tau_U"]),
			n_eff=len(U[cut:]) / max(2.0 * float(p["tau_U"]) + 1.0, 1.0),
			equilibrated=bool(p["ok"])))
	return out


def overlap_table(chs):
	"""Gaussian overlap coefficient between adjacent temperatures: the WHAM feasibility test.

	2 * Phi(-|dE| / 2 sigma) is the area shared by two Gaussians of equal width. Above ~0.2 the
	multiple-histogram method is well conditioned; below ~0.05 the two temperatures are
	effectively independent experiments and nothing determines their relative free energy.
	"""
	g = {}
	for c in chs:
		g.setdefault(c["T"], []).append(c["U"])
	rows = []
	for T in sorted(g):
		U = np.concatenate(g[T])
		rows.append(dict(T=T, n_chains=len(g[T]), mean=U.mean(), sd=U.std(ddof=1)))
	d = pd.DataFrame(rows)
	d["gap_sd"] = np.nan
	d["overlap"] = np.nan
	for i in range(1, len(d)):
		s = 0.5 * (d.sd.iloc[i] + d.sd.iloc[i - 1])
		gap = d["mean"].iloc[i] - d["mean"].iloc[i - 1]
		d.loc[d.index[i], "gap_sd"] = gap / s
		d.loc[d.index[i], "overlap"] = math.erfc(abs(gap) / (2 * s * math.sqrt(2.0)))
	return d


def wham(chs, nbins=400, tol=1e-9, maxit=200000):
	"""Self-consistent multiple-histogram solution. Returns (E bin centres, log Omega, f).

	Everything is in logs: the density of states spans hundreds of orders of magnitude over
	this ladder, so the direct form overflows at the second temperature.
	"""
	allU = np.concatenate([c["U"] for c in chs])
	edges = np.linspace(allU.min(), allU.max(), nbins + 1)
	E = 0.5 * (edges[1:] + edges[:-1])
	counts = np.zeros((len(chs), nbins))
	for i, c in enumerate(chs):
		counts[i] = np.histogram(c["U"], bins=edges)[0]
	# each chain contributes its EFFECTIVE sample count, and its histogram is rescaled to it:
	# WHAM's weights assume independent draws
	neff = np.array([c["n_eff"] for c in chs])
	raw = counts.sum(axis=1)
	w = np.where(raw > 0, neff / np.maximum(raw, 1), 0.0)
	hist = counts * w[:, None]
	beta = np.array([1.0 / c["T"] for c in chs])

	tot = hist.sum(axis=0)
	live = tot > 0
	f = np.zeros(len(chs))
	logN = np.log(np.maximum(neff, 1e-300))
	for it in range(maxit):
		# log Omega_i = log sum_k hist_k(i) - logsumexp_k [log N_k + f_k - beta_k E_i]
		a = logN[:, None] + f[:, None] - np.outer(beta, E)
		m = a.max(axis=0)
		logden = m + np.log(np.exp(a - m).sum(axis=0))
		logOmega = np.full(len(E), -np.inf)
		logOmega[live] = np.log(tot[live]) - logden[live]
		b = logOmega[None, :] - np.outer(beta, E)
		mb = b.max(axis=1)
		fnew = -(mb + np.log(np.exp(b - mb[:, None]).sum(axis=1)))
		fnew -= fnew[0]
		res = float(np.max(np.abs(fnew - f)))
		f = fnew
		if res < tol:
			break
	return E, logOmega, f, it, live, res


def curves(E, logOmega, live, Ts, length):
	"""<E>(T) and C(T) = Var(E)/T^2 from the density of states, per residue for C."""
	e, lo = E[live], logOmega[live]
	rows = []
	for T in Ts:
		a = lo - e / T
		a -= a.max()
		p = np.exp(a)
		p /= p.sum()
		m1 = float((p * e).sum())
		m2 = float((p * e * e).sum())
		rows.append(dict(T=T, U=m1, C=(m2 - m1 * m1) / (T * T) / length))
	return pd.DataFrame(rows)


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--roots", nargs="*", default=HC.LADDER_ROOTS)
	ap.add_argument("--out-dir", default="../docs/figures/thermo")
	ap.add_argument("--tag", default="uam")
	ap.add_argument("--map", default="none", choices=["none", "logrev"])
	ap.add_argument("--length", type=int, default=HC.L_DEFAULT)
	ap.add_argument("--nbins", type=int, default=400)
	ap.add_argument("--tmin", type=float, default=0.0, help="restrict to T >= this")
	ap.add_argument("--tmax", type=float, default=float("inf"))
	ap.add_argument("--min-overlap", type=float, default=0.05,
		help="a temperature interval whose bracketing histograms overlap less than this is "
			"marked untrustworthy in the figure and the table")
	ap.add_argument("--min-eq", type=int, default=1000)
	ap.add_argument("--k-tau", type=float, default=20.0)
	ap.add_argument("--keep-random", action="store_true")
	a = ap.parse_args()
	out = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(HERE, a.out_dir)
	os.makedirs(out, exist_ok=True)

	chs = [c for c in samples(a.roots, a.min_eq, a.k_tau, a.keep_random)
		if a.tmin <= c["T"] <= a.tmax]
	if not chs:
		print("no chains")
		return
	print(f"{len(chs)} chains, {len(set(c['T'] for c in chs))} temperatures, "
		f"{sum(len(c['U']) for c in chs):,} moves, "
		f"{sum(c['n_eff'] for c in chs):.0f} effective samples\n")

	ov = overlap_table(chs)
	print("OVERLAP OF ADJACENT HISTOGRAMS -- read this before the curve")
	print(ov.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
	ov.to_csv(os.path.join(out, f"wham_overlap_{a.tag}.csv"), index=False)
	bad = ov[(ov.overlap < a.min_overlap)]
	print(f"\n{len(bad)} of {len(ov) - 1} intervals overlap less than {a.min_overlap}: "
		f"{', '.join(f'{t:g}' for t in bad['T'])}" if len(bad) else "\nevery interval overlaps")

	E, logOmega, f, it, live, res = wham(chs, a.nbins)
	print(f"\nWHAM: {it + 1} iterations, final residual on f {res:.2e}, "
		f"{live.sum()} of {a.nbins} bins occupied")
	Ts = np.exp(np.linspace(math.log(ov["T"].min()), math.log(ov["T"].max()), 200))
	c = curves(E, logOmega, live, Ts, a.length)
	# flag the stretches that sit inside a gap
	gapT = set()
	for i in range(1, len(ov)):
		if ov.overlap.iloc[i] < a.min_overlap:
			gapT.add((ov["T"].iloc[i - 1], ov["T"].iloc[i]))
	c["trustworthy"] = [not any(lo < t < hi for lo, hi in gapT) for t in c["T"]]
	c.to_csv(os.path.join(out, f"wham_curves_{a.tag}.csv"), index=False)

	grid = HC.per_T(HC.table(a.roots, a.min_eq, a.k_tau, a.length, a.keep_random), a.length)
	grid = grid[(grid["T"] >= a.tmin) & (grid["T"] <= a.tmax)]
	print("\nWHAM AT THE SIMULATED TEMPERATURES, against the direct estimates")
	print(f"{'T':>8} {'<U> wham':>10} {'<U> direct':>11} {'C wham':>8} {'C fluct':>8} "
		f"{'C deriv':>8}  overlap")
	for _, r in grid.iterrows():
		w = curves(E, logOmega, live, [r["T"]], a.length).iloc[0]
		o = ov[ov["T"] == r["T"]].overlap
		o = float(o.iloc[0]) if len(o) and np.isfinite(o.iloc[0]) else float("nan")
		print(f"{r['T']:8g} {w['U']:10.0f} {r['U']:11.0f} {w['C']:8.3f} {r['C_fluct']:8.3f} "
			f"{r['C_deriv']:8.3f}  {o:7.3f}")

	figure(c, grid, ov, os.path.join(out, f"wham_{a.tag}.png"), a.tag, a.min_overlap)


def figure(c, grid, ov, path, tag, min_overlap):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
	ok = c[c.trustworthy]
	ax[0].plot(c["T"], c["U"], "-", color=GREY, lw=1.0)
	ax[0].plot(ok["T"], ok["U"], ".", color=INK, ms=2)
	ax[0].errorbar(grid["T"], grid["U"], yerr=grid["U_se"], fmt="o", color=COOL, ms=4, lw=1.1)
	ax[0].set_ylabel("$\\langle U \\rangle$", fontsize=9)
	ax[0].set_yscale("log")
	ax[0].set_title("The caloric curve: WHAM vs the runs", fontsize=10)

	ax[1].plot(c["T"], c["C"], "-", color=GREY, lw=1.0, label="WHAM (grey: inside a gap)")
	ax[1].plot(ok["T"], ok["C"], ".", color=INK, ms=2, label="WHAM, histograms overlap")
	ax[1].plot(grid["T"], grid["C_fluct"], "o", color=COOL, ms=4, label="$\\mathrm{Var}(U)/T^2$")
	ax[1].plot(grid["T"], grid["C_deriv"], "s--", color=WARM, ms=4, lw=1.2,
		label="$d\\langle U\\rangle/dT$")
	ax[1].set_ylabel("$C$ per residue", fontsize=9)
	ax[1].set_yscale("log")
	ax[1].legend(fontsize=7)
	ax[1].set_title("The heat capacity, three ways", fontsize=10)

	ax[2].plot(ov["T"], ov["overlap"], "o-", color=INK, ms=4, lw=1.2)
	ax[2].axhline(min_overlap, color=WARM, lw=1, ls=":")
	ax[2].annotate(f"{min_overlap:g}: below this the interval carries no information",
		xy=(0.03, 0.92), xycoords="axes fraction", fontsize=8, color="#4b5563")
	ax[2].set_ylabel("overlap with the next colder histogram", fontsize=9)
	ax[2].set_yscale("log")
	ax[2].set_title("Why the method is or is not usable here", fontsize=10)

	for z in ax:
		z.set_xscale("log")
		z.set_xlabel("$T$", fontsize=9)
		z.grid(alpha=0.25, lw=0.5)
		z.tick_params(labelsize=8)
	fig.suptitle(f"Multiple-histogram (Ferrenberg--Swendsen) reweighting, {tag}", fontsize=10.5)
	fig.tight_layout()
	fig.savefig(path, dpi=150, bbox_inches="tight")
	print(f"\nwrote {path}")


if __name__ == "__main__":
	main()
