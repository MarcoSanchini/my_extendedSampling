"""
Figures for docs/logquad_energy.tex: the mapped energy U = f(U_am), its derivative, and the
van-der-Waals-like response that makes the cold end bistable.

  cd softmax/monte_carlo && python -u plot_logquad_energy.py --hot pten1d5r_study/hot/scores_1dec.csv

Everything is CPU and reuses the scored frames. Four figures into docs/figures/:

  logquad_map        the fit over the data, and the same curve read backwards as f(U_am)
  logquad_fprime     f'(U_am): non-monotone, with a minimum near U_am ~ 8000. This is the
                     whole reason a MONOTONE f can produce two stable states.
  logquad_response   T_f*(U_am) = f'(U_am) T_am(U_am), the multivalued response, and the same
                     thing as an S-curve of the sampled <U> against T_f
  logquad_ladder     the temperature dictionary T_f*(T_am), with the cold fold
"""
import argparse
import glob
import math
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uam_vs_rmsd as u  # noqa: E402
import logquad_sweep as L  # noqa: E402

FIGDIR = os.path.join(HERE, "..", "docs", "figures")
INK, WARM, COOL, GREY, GREEN = "#1a1a1a", "#b45309", "#0e7490", "#9ca3af", "#15803d"
# the ladder, as medians of the scored frames (logquad_sweep.py's table)
T_AM = np.array([1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 16, 24, 32, 48, 64, 96, 128, 192, 316,
	500, 700, 1000], float)
U_AM = np.array([54, 152, 314, 454, 652, 961, 1330, 1547, 1762, 1933, 2952, 3633, 4230, 5176,
	5828, 7388, 8758, 11423, 16348, 23862, 30691, 44388], float)


def fprime(U, h=None):
	h = (1e-4 * np.asarray(U, float)) if h is None else h
	return (L.f_np(np.asarray(U, float) + h) - L.f_np(np.asarray(U, float) - h)) / (2 * h)


def save(fig, name):
	os.makedirs(FIGDIR, exist_ok=True)
	p = os.path.abspath(os.path.join(FIGDIR, name + ".png"))
	fig.savefig(p, dpi=190, bbox_inches="tight")
	plt.close(fig)
	print("wrote", p)


def load_frames(a):
	s, _, _ = u.load(a)
	nat = [p for p in (os.path.join(HERE, "energy_rmsd", f) for f in
		("natural_scores.csv", "natural2_scores.csv", "natural3_scores.csv")) if os.path.isfile(p)]
	rnd = sorted(glob.glob(os.path.join(HERE, "energy_rmsd", "matched_random*_scores.csv")))
	def cat(paths):
		if not paths:
			return pd.DataFrame(columns=["rmsd_ref", "U_am"])
		d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
		return d[d.frame_id != "reference"].drop_duplicates("frame_id")
	return s, cat(nat), cat(rnd)


def fig_map(a, s, nat, rnd):
	fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.5))
	g = np.logspace(math.log10(20), math.log10(6e4), 600)
	rg = L.f_np(g)

	sc = ax[0].scatter(s.rmsd_ref, s.U_am, c=np.log10(s["T"]), s=3, cmap="viridis",
		alpha=0.35, linewidths=0, zorder=2)
	if len(nat):
		ax[0].scatter(nat.rmsd_ref, nat.U_am, s=9, facecolors="none", edgecolors=WARM,
			linewidths=0.6, zorder=4, label=f"natural homologues (n={len(nat)})")
	if len(rnd):
		ax[0].scatter(rnd.rmsd_ref, rnd.U_am, s=5, color=GREY, alpha=0.5, linewidths=0,
			zorder=1, label=f"random mutants, held out (n={len(rnd)})")
	ax[0].plot(rg, g, color=INK, lw=2.0, zorder=5, label="fit")
	ax[0].set_xscale("log"); ax[0].set_yscale("log")
	ax[0].set_xlabel("RMSD of the decode to the reference decode, $r$ (Å)")
	ax[0].set_ylabel("$U_{am}$")
	ax[0].set_title(f"The fit: $U_{{am}} = e^{{{L.A}}} r^{{{L.B} {L.C:+g}\\,\\ln r}}$\n"
		f"sampled frames n={len(s)}, coloured by temperature", fontsize=10)
	h, lab = ax[0].get_legend_handles_labels()
	ax[0].legend(h, lab, fontsize=8, loc="lower right", framealpha=0.9)
	cb = fig.colorbar(sc, ax=ax[0], pad=0.02)
	cb.set_label("$\\log_{10} T$ (the $U_{am}$ ladder)", fontsize=8)
	cb.ax.tick_params(labelsize=7)

	ax[1].plot(g, L.f_np(g), color=INK, lw=2.0, zorder=4, label="$f(U_{am})$, the energy sampled")
	ax[1].plot(T_AM * 0 + U_AM, L.f_np(U_AM), "o", color=COOL, ms=4.5, zorder=5,
		label="ladder medians")
	U_cap = math.exp(L.A + L.B * math.log(L.R_CAP) + L.C * math.log(L.R_CAP) ** 2)
	ax[1].axvline(U_cap, color=WARM, lw=1.2, ls="--", zorder=3)
	ax[1].annotate("linear above $r_{cap}$ = %g A ($U_{am}$ = %s).\n"
		"The fit's own maximum is at 33 A, where it would\nturn over and invert the order."
		% (L.R_CAP, f"{U_cap:.0f}"),
		xy=(U_cap, L.f_np(U_cap)), xytext=(0.03, 0.72), textcoords="axes fraction", fontsize=8,
		color=WARM, arrowprops=dict(arrowstyle="->", color=WARM, lw=0.8))
	for T, U in zip(T_AM, U_AM):
		if T in (1, 8, 64, 500, 1000):
			ax[1].annotate(f"$T$={T:g}", xy=(U, L.f_np(U)), xytext=(3, -11),
				textcoords="offset points", fontsize=7.5, color=COOL)
	ax[1].set_xscale("log"); ax[1].set_yscale("log")
	ax[1].set_xlabel("$U_{am}$")
	ax[1].set_ylabel("$f(U_{am})$: predicted deviation (Å)")
	ax[1].set_title("The same curve read backwards: the energy in ångströms", fontsize=10)
	ax[1].legend(fontsize=8, loc="lower right")
	for x in ax:
		x.grid(alpha=0.25, lw=0.5)
	save(fig, "logquad_map")


def fig_fprime(a):
	fig, ax = plt.subplots(figsize=(7.2, 4.4))
	g = np.logspace(math.log10(20), math.log10(6e4), 1200)
	fp = fprime(g)
	ax.plot(g, fp, color=INK, lw=2.0, zorder=4)
	i = int(np.argmin(fp))
	ax.plot([g[i]], [fp[i]], "o", color=WARM, ms=7, zorder=6)
	ax.annotate(f"minimum: $f'$ = {fp[i]:.2e} Å per unit $U_{{am}}$\nat $U_{{am}}$ = {g[i]:.0f}"
		f" ($r$ = {L.f_np(g[i]):.1f} Å, $T\\approx${T_AM[np.argmin(np.abs(U_AM - g[i]))]:g})",
		xy=(g[i], fp[i]), xytext=(0.30, 0.62), textcoords="axes fraction", fontsize=9,
		color=WARM, arrowprops=dict(arrowstyle="->", color=WARM, lw=0.9))
	fpl = fprime(U_AM)
	ax.plot(U_AM, fpl, "o", color=COOL, ms=4.5, zorder=5, label="ladder medians")
	for T, U, y in zip(T_AM, U_AM, fpl):
		if T in (1, 2, 8, 64, 1000):
			ax.annotate(f"$T$={T:g}", xy=(U, y), xytext=(4, 5), textcoords="offset points",
				fontsize=7.5, color=COOL)
	ax.set_xscale("log"); ax.set_yscale("log")
	ax.set_xlabel("$U_{am}$")
	ax.set_ylabel("$f'(U_{am})$  (Å per unit of $U_{am}$)")
	ax.set_title("$f$ is monotone but $f'$ is not: it falls by a factor of 8, then rises again.\n"
		"A temperature change rescales $U$ by a constant; this does not.", fontsize=10)
	ax.legend(fontsize=8, loc="lower left")
	ax.grid(alpha=0.25, lw=0.5)
	save(fig, "logquad_fprime")


def ladder_curve():
	"""T_f*(U) on the measured ladder, and the local stability exponent."""
	p = np.gradient(np.log(U_AM), np.log(T_AM))
	q = np.gradient(np.log(L.f_np(U_AM)), np.log(U_AM))
	return fprime(U_AM) * T_AM, q - 1.0 + 1.0 / p, p, q


def fig_response(a):
	Tf, e, p, q = ladder_curve()
	unst = e < 0
	fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.6))

	def seg(x, y, mask, **kw):
		# draw the unstable stretch as one piece, including the links to its neighbours
		idx = np.where(mask)[0]
		lo, hi = idx.min(), idx.max() + 1
		return x[lo:hi + 1], y[lo:hi + 1]

	# Below the ladder's coldest point nothing is measured, so this branch is extrapolated
	# with the cold-end exponent U ~ T^p. It is where the third root must lie: f'(U) -> 0
	# at the floor, and T_f* with it.
	p_cold = p[0]
	Uc = np.logspace(math.log10(3), math.log10(U_AM[0]), 60)
	Tf_c = fprime(Uc) * T_AM[0] * (Uc / U_AM[0]) ** (1.0 / p_cold)
	ax[0].plot(Uc, Tf_c, ":", color=INK, lw=1.4, zorder=3, label="extrapolated below the ladder")
	ax[0].plot(U_AM, Tf, "-", color=INK, lw=1.6, zorder=3)
	xs, ys = seg(U_AM, Tf, unst)
	ax[0].plot(xs, ys, "--", color=WARM, lw=2.6, zorder=4,
		label="thermodynamically unstable\n($\\mathrm{d}\\ln T_f^*/\\mathrm{d}\\ln U < 0$)")
	ax[0].plot(U_AM[~unst], Tf[~unst], "o", color=INK, ms=4.5, zorder=5, label="stable")
	ax[0].plot(U_AM[unst], Tf[unst], "o", color=WARM, ms=5.5, zorder=6)
	Tline = 0.0019
	gU = np.concatenate([Uc, U_AM]); gT = np.concatenate([Tf_c, Tf])
	ax[0].axhline(Tline, color=COOL, lw=1.2, zorder=2)
	roots = []
	for i in range(len(gU) - 1):
		if (gT[i] - Tline) * (gT[i + 1] - Tline) <= 0:
			w = (Tline - gT[i]) / (gT[i + 1] - gT[i]) if gT[i + 1] != gT[i] else 0.
			roots.append(gU[i] * (gU[i + 1] / gU[i]) ** w)
	ax[0].plot(roots, [Tline] * len(roots), "x", color=COOL, ms=9, mew=2, zorder=7)
	ax[0].annotate(f"one temperature, $T_f$ = {Tline:g} A, {len(roots)} states:\n"
		f"$U_{{am}}$ = " + ", ".join(f"{r:.0f}" for r in roots) + "\n(outer two stable, middle one not)",
		xy=(roots[-1], Tline), xytext=(0.28, 0.72), textcoords="axes fraction", fontsize=8.5,
		color=COOL, arrowprops=dict(arrowstyle="->", color=COOL, lw=0.8))
	for T, U, y in zip(T_AM, U_AM, Tf):
		if T in (1, 2, 5, 8, 64):
			ax[0].annotate(f"$T$={T:g}", xy=(U, y), xytext=(5, 4), textcoords="offset points",
				fontsize=7.5, color=GREY)
	ax[0].set_xscale("log"); ax[0].set_yscale("log")
	ax[0].set_xlim(3, 2.5e4)
	ax[0].set_ylim(3e-4, 3e-2)
	ax[0].set_xlabel("$U_{am}$ of the equilibrium state")
	ax[0].set_ylabel("$T_f^* = f'(U_{am})\\,T_{am}$  (Å)")
	ax[0].set_title("The response is multivalued: one $T_f$, three states", fontsize=10)
	ax[0].legend(fontsize=8, loc="upper left")

	r, rc = L.f_np(U_AM), L.f_np(Uc)
	keep = T_AM <= 16
	ax[1].plot(Tf_c, rc, ":", color=INK, lw=1.4, zorder=3)
	ax[1].plot(Tf[keep], r[keep], "-", color=INK, lw=1.6, zorder=3)
	xs, ys = seg(Tf, r, unst)
	ax[1].plot(xs, ys, "--", color=WARM, lw=2.6, zorder=4, label="unstable: never occupied")
	ax[1].plot(Tf[keep & ~unst], r[keep & ~unst], "o", color=INK, ms=4.5, zorder=5)
	ax[1].plot(Tf[unst], r[unst], "o", color=WARM, ms=5.5, zorder=6)
	lo, hi = Tf[unst].min(), Tf[unst].max()
	ax[1].axvspan(lo, hi, color=WARM, alpha=0.12, zorder=1)
	ax[1].annotate("", xy=(hi, r[unst].max() * 1.6), xytext=(hi, rc.min() * 1.05),
		arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.6))
	ax[1].annotate("warming past the fold:\nthe chain jumps", xy=(hi, 1.0),
		xytext=(0.55, 0.13), textcoords="axes fraction", fontsize=8.5, color=GREEN)
	ax[1].annotate(f"two stable states coexist here\n($T_f$ {lo:.5f}-{hi:.5f}), and the\nstates between them belong\nto no temperature at all",
		xy=((lo * hi) ** 0.5, 0.62), xytext=(0.03, 0.70), textcoords="axes fraction",
		fontsize=8.5, color=WARM)
	ax[1].set_xscale("log"); ax[1].set_yscale("log")
	ax[1].set_xlim(1.1e-3, 6e-3)
	ax[1].set_xlabel("$T_f$, the mapped temperature (A)")
	ax[1].set_ylabel("$\\langle U\\rangle = f(U_{am})$ of the state (A)")
	ax[1].set_title("Zoom on the fold: the S-curve the chains will meet", fontsize=10)
	ax[1].legend(fontsize=8, loc="lower right")
	for x in ax:
		x.grid(alpha=0.25, lw=0.5)
	save(fig, "logquad_response")
	return Tf, e, p, q, roots


def fig_ladder(a):
	Tf, e, p, q = ladder_curve()
	m = e < 0
	fig, (ax, ins) = plt.subplots(1, 2, figsize=(11.0, 4.2),
		gridspec_kw=dict(width_ratios=[1.45, 1.0]))
	ax.plot(T_AM, Tf, "-o", color=INK, lw=1.6, ms=4.5, zorder=4)
	ax.plot(T_AM[m], Tf[m], "o", color=WARM, ms=7, zorder=5,
		label="unstable under the mapped energy")
	ax.set_xscale("log"); ax.set_yscale("log")
	ax.set_xlabel("$T_{am}$, temperature of the existing ladder")
	ax.set_ylabel("$T_f^*$, the mapped temperature that reaches it (A)")
	ax.set_title("The temperature dictionary", fontsize=10)
	for T, y in zip(T_AM, Tf):
		if T in (1, 2, 5, 8, 64, 500, 1000):
			ax.annotate(f"{y:.4g}", xy=(T, y), xytext=(4, -10), textcoords="offset points",
				fontsize=7.5, color=GREY)
	ax.legend(fontsize=8, loc="upper left")
	ax.grid(alpha=0.25, lw=0.5)

	# the fold is a 30% dip on a curve that spans three decades: it needs its own axes
	k = T_AM <= 8
	ins.plot(T_AM[k], Tf[k], "-o", color=INK, lw=1.5, ms=5)
	ins.plot(T_AM[k & m], Tf[k & m], "o", color=WARM, ms=8, zorder=5)
	ins.axhspan(Tf[m].min(), Tf[m].max(), color=WARM, alpha=0.12)
	ins.annotate(f"every mapped temperature in this band\n({Tf[m].min():.5f}-{Tf[m].max():.5f} A) "
		f"is reached by\ntwo different ladder temperatures",
		xy=(2, Tf[m].min()), xytext=(0.06, 0.70), textcoords="axes fraction", fontsize=8,
		color=WARM)
	for T, y in zip(T_AM[k], Tf[k]):
		ins.annotate(f"$T$={T:g}", xy=(T, y), xytext=(2, 6), textcoords="offset points",
			fontsize=7, color=GREY)
	ins.set_xscale("log")
	ins.set_xticks([1, 2, 4, 8]); ins.set_xticklabels(["1", "2", "4", "8"])
	ins.set_xlabel("$T_{am}$")
	ins.set_title("the fold, zoomed on the cold end", fontsize=10)
	ins.grid(alpha=0.25, lw=0.5)
	save(fig, "logquad_ladder")


def entropy_curve():
	"""S(U_am) = int dU / T_am(U), the ladder read as a density of states, plus the cold
	extrapolation. Everything below U_am ~ 50 is fiction: one substitution already costs
	tens of units of U_am, so the continuum does not exist there. Shaded in the figure."""
	p0 = np.gradient(np.log(U_AM), np.log(T_AM))[0]
	g = np.logspace(0.0, math.log10(4.4e4), 40000)
	lnT = np.interp(np.log(g), np.log(U_AM), np.log(T_AM))
	lnT = np.where(g < U_AM[0], np.log(T_AM[0] * (g / U_AM[0]) ** (1.0 / p0)), lnT)
	Tam = np.exp(lnT)
	S = np.concatenate([[0.0], np.cumsum(np.diff(g) / ((Tam[:-1] + Tam[1:]) / 2))])
	return g, Tam, S


def fig_free_energy(a):
	g, Tam, S = entropy_curve()
	f = L.f_np(g)
	fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.6))

	# left: the effective temperature a mapped chain feels, T_f / f'(U)
	for Tf, col in zip([0.0019, 0.0030, 0.0180], [COOL, INK, GREEN]):
		ax[0].plot(g, Tf / fprime(g), color=col, lw=1.8, label=f"$T_f$ = {Tf:g} \u00c5")
	ax[0].set_xscale("log"); ax[0].set_yscale("log")
	ax[0].set_xlim(10, 4.4e4)
	ax[0].set_xlabel("$U_{am}$ of the current state")
	ax[0].set_ylabel("$T_{eff} = T_f / f'(U_{am})$  (on the $U_{am}$ scale)")
	ax[0].set_title("The chain heats itself as it leaves the reference:\n"
		"$T_{eff}$ rises with $U_{am}$ over the whole folded range", fontsize=10)
	ax[0].legend(fontsize=8, loc="upper left")
	ax[0].grid(alpha=0.25, lw=0.5)

	# right: the free energy F(U) = f(U)/T_f - S(U)
	for Tf, col in zip([0.0016, 0.0019, 0.0022, 0.0026, 0.0030], [COOL, WARM, INK, GREEN, GREY]):
		F = f / Tf - S
		ax[1].plot(g, F, color=col, lw=1.7, label=f"$T_f$ = {Tf:g}")
		m = g > 600
		i = int(np.argmin(F[m]))
		ax[1].plot([g[m][i]], [F[m][i]], "o", color=col, ms=5)
	ax[1].axhline(0, color="k", lw=0.8, ls=":")
	ax[1].axvspan(1, 50, color=GREY, alpha=0.25, zorder=0)
	ax[1].annotate("no continuum here:\none substitution is\nalready $U_{am}\\sim$10-30",
		xy=(7, 0), xytext=(0.03, 0.08), textcoords="axes fraction", fontsize=8, color="#4b5563")
	ax[1].set_xscale("log")
	ax[1].set_xlim(1, 2e4); ax[1].set_ylim(-250, 420)
	ax[1].set_xlabel("$U_{am}$")
	ax[1].set_ylabel("$F(U) = f(U)/T_f - S(U)$  (nats)")
	ax[1].set_title("Two minima; the left edge IS the reference.\n"
		"They exchange stability near $T_f \\approx$ 0.0020 \u00c5", fontsize=10)
	ax[1].legend(fontsize=8, loc="upper right")
	ax[1].grid(alpha=0.25, lw=0.5)
	save(fig, "logquad_freeenergy")



def fig_pilot(root):
	"""The pilot trajectories: the mapped energy and the Hamming distance, both starts."""
	import logquad_sweep as LS
	runs = LS.runs(root)
	if not runs:
		print("no pilot chains under", root)
		return
	Ts = sorted({t for t, _, _ in runs})
	cmap = plt.get_cmap("viridis")
	norm = matplotlib.colors.LogNorm(min(Ts), max(Ts))
	fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.6))
	for T, kind, r in runs:
		d = LS.read(r)
		if d is None or len(d) < 10:
			continue
		col = cmap(norm(T))
		st = "-" if kind == "ref" else "--"
		ax[0].plot(d.move, d.U, st, color=col, lw=1.3)
		ax[1].plot(d.move, d.Hd_to_ref, st, color=col, lw=1.3)
		if kind == "hom" and T in (0.0012, 0.0052, 0.018, 0.19, 1.0):
			ax[0].annotate(f"$T_f$={T:g}", xy=(d.move.iloc[-1], d.U.iloc[-1]), xytext=(4, -3),
				textcoords="offset points", fontsize=7.5, color=col)
	ax[0].set_yscale("log")
	ax[0].set_xlim(0, 6200)
	ax[0].set_ylabel("$U = f(U_{am})$  (A)")
	ax[0].set_title("Solid: started at the reference. Dashed: at the homologue.\n"
		"Labels are $T_f$ in angstroms.", fontsize=10)
	ax[1].set_ylabel("Hamming distance to the reference")
	ax[1].set_title("Below $T_f$ = 0.018 the reference start never moves,\n"
		"and the homologue start never comes in", fontsize=10)
	ax[1].annotate("the $T_f$ = 0.018 reference chain waits 1150 moves\n"
		"for its first acceptance, against the 871 predicted\n"
		"from the single-mutant table", xy=(1150, 10), xytext=(0.30, 0.18),
		textcoords="axes fraction", fontsize=8, color="#0e7490",
		arrowprops=dict(arrowstyle="->", color="#0e7490", lw=0.8))
	for x in ax:
		x.set_xlabel("move")
		x.grid(alpha=0.25, lw=0.5)
	cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
	cb.set_label("$T_f$ (A)", fontsize=8)
	cb.ax.tick_params(labelsize=7)
	save(fig, "logquad_pilot")


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--ladder", default=os.path.join(HERE, "energy_rmsd", "scores.csv"))
	ap.add_argument("--hot", default=os.path.join(HERE, "pten1d5r_study", "hot", "scores.csv"))
	ap.add_argument("--controls", default=os.path.join(HERE, "energy_rmsd", "controls_scores.csv"))
	ap.add_argument("--extra", nargs="*", default=None)
	ap.add_argument("--converged-only", action="store_true")
	ap.add_argument("--target", default="rmsd_ref")
	ap.add_argument("--pilot", default=None,
		help="also draw the pilot trajectories under this directory")
	a = ap.parse_args()
	if a.extra is None:
		a.extra = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
			("extra_scores.csv", "extra2_scores.csv", "extra3_scores.csv", "band40_scores.csv"))
			if os.path.isfile(x)]
	if a.pilot:
		fig_pilot(a.pilot)
	s, nat, rnd = load_frames(a)
	fig_map(a, s, nat, rnd)
	fig_fprime(a)
	Tf, e, p, q, roots = fig_response(a)
	fig_ladder(a)
	fig_free_energy(a)
	t = pd.DataFrame({"T_am": T_AM, "U_am": U_AM, "r": L.f_np(U_AM).round(3),
		"f_prime": fprime(U_AM), "T_f_star": Tf.round(6), "p": p.round(2), "q": q.round(2),
		"dlnTf_dlnU": e.round(2), "stable": e >= 0})
	out = os.path.join(HERE, "energy_rmsd", "u_of_rmsd", "mapped_response.csv")
	t.to_csv(out, index=False)
	print("\n" + t.to_string(index=False))
	print("\nwrote", out)
	print(f"unstable stretch: T_am {T_AM[e < 0].min():g}-{T_AM[e < 0].max():g}, "
		f"U_am {U_AM[e < 0].min():.0f}-{U_AM[e < 0].max():.0f}, "
		f"r {L.f_np(U_AM[e < 0]).min():.2f}-{L.f_np(U_AM[e < 0]).max():.2f} A; "
		f"T_f band {Tf[e < 0].min():.5f}-{Tf[e < 0].max():.5f}")


if __name__ == "__main__":
	main()
