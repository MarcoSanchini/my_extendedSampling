"""
Figures for docs/energy_in_angstroms.tex: the energy as the deviation fitted directly, r = g(U_am).

  cd softmax/monte_carlo && python -u plot_logrev_energy.py --hot pten1d5r_study/hot/scores_1dec.csv

CPU only; reuses the scored frames. Six figures into docs/figures/:

  logrev_fit          the five candidate forms over the data, and their error in angstroms
  logrev_predicted    predicted against measured r, and the residual, per frame
  logrev_map          g(U_am) against the inverted forward fit f(U_am): the cusp and the cap
  logrev_response     T_f*(U) for both directions, with the exact stability exponent
  logrev_freeenergy   F(U) = g(U)/T_f - S(U) for both: two minima against one
  logrev_decode       predicted against decoded deviation on the 800 production frames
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
import fit_r_of_uam as R  # noqa: E402

FIGDIR = os.path.join(HERE, "..", "docs", "figures")
INK, WARM, COOL, GREY, GREEN, PLUM = "#1a1a1a", "#b45309", "#0e7490", "#9ca3af", "#15803d", "#7e22ce"
P, Q, S = 0.1216, -0.4698, 0.0660
U_MIN = math.exp(-Q / (2 * S))
T_AM = np.array([1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 16, 24, 32, 48, 64, 96, 128, 192, 316,
	500, 700, 1000], float)
U_AM = np.array([54, 152, 314, 454, 652, 961, 1330, 1547, 1762, 1933, 2952, 3633, 4230, 5176,
	5828, 7388, 8758, 11423, 16348, 23862, 30691, 44388], float)


def g(U):
	lu = np.log(np.maximum(np.asarray(U, float), U_MIN))
	return np.exp(P + Q * lu + S * lu * lu)


def gprime(U):
	U = np.asarray(U, float)
	out = np.zeros_like(U)
	m = U > U_MIN
	lu = np.log(U[m])
	out[m] = g(U[m]) * (Q + 2 * S * lu) / U[m]
	return out


def fprime(U):
	h = 1e-4 * np.asarray(U, float)
	return (L.f_np(np.asarray(U, float) + h) - L.f_np(np.asarray(U, float) - h)) / (2 * h)


def entropy_curve(top=5.6e4, n=80000):
	"""S(U) = int dU / T_am(U) from the measured ladder, with the cold power-law tail."""
	p0 = np.gradient(np.log(U_AM), np.log(T_AM))[0]
	x = np.logspace(0.0, math.log10(top), n)
	lnT = np.interp(np.log(x), np.log(U_AM), np.log(T_AM))
	lnT = np.where(x < U_AM[0], np.log(T_AM[0] * (x / U_AM[0]) ** (1.0 / p0)), lnT)
	Tam = np.exp(lnT)
	Sc = np.concatenate([[0.0], np.cumsum(np.diff(x) / ((Tam[:-1] + Tam[1:]) / 2))])
	return x, Tam, Sc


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


# --------------------------------------------------------------------- figures
def fig_fit(a, s, nat, rnd):
	d = R.training_set(a)
	U, r = d.U_am.to_numpy(), d.rmsd_ref.to_numpy()
	fits = {n: R.fit(n, U, r)[0] for n in R.GFORMS}
	x = np.logspace(math.log10(28), math.log10(6e4), 600)
	fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.6))

	sc = ax[0].scatter(s.U_am, s.rmsd_ref, c=np.log10(s["T"]), s=3, cmap="viridis",
		alpha=0.3, linewidths=0, zorder=2)
	if len(nat):
		ax[0].scatter(nat.U_am, nat.rmsd_ref, s=9, facecolors="none", edgecolors=WARM,
			linewidths=0.6, zorder=4, label=f"natural homologues (n={len(nat)})")
	if len(rnd):
		ax[0].scatter(rnd.U_am, rnd.rmsd_ref, s=5, color=GREY, alpha=0.5, linewidths=0,
			zorder=1, label=f"random mutants, held out (n={len(rnd)})")
	for n, col, ls in (("logquad", INK, "-"), ("shift", GREEN, "--"), ("harm", PLUM, ":")):
		ax[0].plot(x, R.GFORMS[n][0](x, *fits[n]), color=col, lw=1.9, ls=ls, zorder=5,
			label=f"{n}: {R.GFORMS[n][2]}")
	ax[0].plot(x, R.invert_forward(x), color=COOL, lw=1.6, ls="-.", zorder=5,
		label="the inverted forward fit (what was sampled)")
	ax[0].set_xscale("log"); ax[0].set_yscale("log")
	ax[0].set_xlabel("$U_{am}$")
	ax[0].set_ylabel("$r$: RMSD of the decode to the reference decode (Å)")
	ax[0].set_title(f"Fitted in the direction we use: $r(U_{{am}})$\n"
		f"{len(d)} points, {len(s)} sampled frames coloured by temperature", fontsize=10)
	ax[0].legend(fontsize=7.5, loc="upper left", framealpha=0.9)
	cb = fig.colorbar(sc, ax=ax[0], pad=0.02); cb.set_label("$\\log_{10} T$", fontsize=8)
	cb.ax.tick_params(labelsize=7)

	edges = np.array([0.29, 0.8, 1.5, 2.5, 4, 7, 12, 30])
	mid = np.sqrt(edges[:-1] * edges[1:])
	for n, col, mk in (("logquad", INK, "o"), ("shift", GREEN, "s"), ("harm", PLUM, "^")):
		pr = R.GFORMS[n][0](U, *fits[n])
		y = [np.mean(np.abs(pr[m] - r[m])) if (m := (r >= lo) & (r < hi)).any() else np.nan
			for lo, hi in zip(edges[:-1], edges[1:])]
		ax[1].plot(mid, y, mk + "-", color=col, lw=1.6, ms=5, label=n)
	pr = R.invert_forward(U)
	y = [np.mean(np.abs(pr[m] - r[m])) if (m := (r >= lo) & (r < hi)).any() else np.nan
		for lo, hi in zip(edges[:-1], edges[1:])]
	ax[1].plot(mid, y, "d-.", color=COOL, lw=1.6, ms=5, label="inverted forward fit")
	ax[1].set_xscale("log"); ax[1].set_yscale("log")
	ax[1].set_xlabel("measured $r$ (Å)")
	ax[1].set_ylabel("mean $|$predicted $-$ measured$|$ (Å)")
	ax[1].set_title("Error where it matters, in ångströms, by band of $r$", fontsize=10)
	ax[1].legend(fontsize=8, loc="upper left")
	for z in ax:
		z.grid(alpha=0.25, lw=0.5)
	save(fig, "logrev_fit")


def fig_predicted(a, s, nat, rnd):
	"""The direct-fit replacement for f_of_uam.png: predicted deviation against the measured
	one, per frame, and the residual. The inverted fit's version of this plot is the one that
	hid its bias -- on a log-log axis spanning two decades a factor 1.1 is invisible, so the
	residual panel, in angstroms against the measured r, is the one that decides."""
	d = R.training_set(a)
	U, r = d.U_am.to_numpy(), d.rmsd_ref.to_numpy()
	par = R.fit("logquad", U, r)[0]
	lim = (0.25, 33.0)
	fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.6))

	for df, col, lab, kw in (
			(s, None, f"sampled frames (n={len(s)})", {}),
			(nat, WARM, f"natural homologues (n={len(nat)})",
				{"facecolors": "none", "linewidths": 0.6, "s": 11}),
			(rnd, GREY, f"random mutants, held out (n={len(rnd)})",
				{"alpha": 0.5, "linewidths": 0, "s": 6})):
		if not len(df):
			continue
		pr = R.GFORMS["logquad"][0](df.U_am.to_numpy(), *par)
		if col is None:
			sc = ax[0].scatter(df.rmsd_ref, pr, c=np.log10(df["T"]), s=3, cmap="viridis",
				alpha=0.3, linewidths=0, zorder=2)
		else:
			ax[0].scatter(df.rmsd_ref, pr, color=col, edgecolors=col, zorder=4, label=lab, **kw)
	ax[0].scatter([], [], color="#4c7fa8", s=12, linewidths=0, label=f"sampled frames (n={len(s)})")
	ax[0].plot(lim, lim, color=INK, lw=1.3, ls="--", zorder=5, label="$y = x$")
	ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(*lim); ax[0].set_ylim(*lim)
	ax[0].set_aspect("equal")
	ax[0].set_xlabel("measured $r$: RMSD of the decode to the reference decode (Å)")
	ax[0].set_ylabel("predicted $g(U_{am})$ (Å)")
	ax[0].set_title("The energy against what it predicts\n"
		f"direct fit, {len(d)} fitted points; randoms never fitted", fontsize=10)
	ax[0].legend(fontsize=7.5, loc="upper left", framealpha=0.9)
	cb = fig.colorbar(sc, ax=ax[0], pad=0.02); cb.set_label("$\\log_{10} T$", fontsize=8)
	cb.ax.tick_params(labelsize=7)

	for df, col, lab, kw in (
			(s, COOL, "sampled frames", {"alpha": 0.25, "linewidths": 0, "s": 3}),
			(nat, WARM, "natural homologues",
				{"facecolors": "none", "linewidths": 0.6, "s": 11})):
		if not len(df):
			continue
		m = df.rmsd_ref.to_numpy()
		pr = R.GFORMS["logquad"][0](df.U_am.to_numpy(), *par)
		ax[1].scatter(m, pr - m, color=col, edgecolors=col, zorder=3, label=lab, **kw)
	edges = np.array([0.29, 0.8, 1.5, 2.5, 4, 7, 12, 30])
	mid = np.sqrt(edges[:-1] * edges[1:])
	pr_all = R.GFORMS["logquad"][0](U, *par)
	inv_all = R.invert_forward(U)
	for vals, col, mk, lab in ((pr_all, INK, "o", "direct fit, median per band"),
			(inv_all, PLUM, "d", "inverted forward fit, median per band")):
		y = [np.median(vals[m] - r[m]) if (m := (r >= lo) & (r < hi)).any() else np.nan
			for lo, hi in zip(edges[:-1], edges[1:])]
		ax[1].plot(mid, y, mk + "-", color=col, lw=1.8, ms=5, zorder=6, label=lab)
	ax[1].axhline(0.0, color=INK, lw=1.0, ls="--", zorder=5)
	ax[1].set_xscale("log"); ax[1].set_xlim(*lim); ax[1].set_ylim(-6.5, 7.5)
	ax[1].set_xlabel("measured $r$ (Å)")
	ax[1].set_ylabel("predicted $-$ measured (Å)")
	ax[1].set_title("The residual, in ångströms: where the bias lives", fontsize=10)
	ax[1].legend(fontsize=8, loc="upper left")
	for z in ax:
		z.grid(alpha=0.25, lw=0.5)
	save(fig, "logrev_predicted")


def fig_map(a):
	x = np.logspace(math.log10(5), math.log10(6e4), 1200)
	fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.6))
	ax[0].plot(x, g(x), color=INK, lw=2.1, label="$g(U_{am})$, fitted as $r(U_{am})$")
	ax[0].plot(x, L.f_np(x), color=COOL, lw=1.8, ls="-.", label="$f(U_{am})$, the inverted fit")
	ax[0].axvline(U_MIN, color=GREEN, lw=1.1, ls="--")
	ax[0].annotate(f"$g$ turns over at $U_{{am}}$={U_MIN:.1f}\n($r$ = {g(U_MIN):.3f} Å) and is"
		"\nFLAT there: slope zero, no cusp",
		xy=(U_MIN, g(U_MIN)), xytext=(0.06, 0.70), textcoords="axes fraction", fontsize=8,
		color=GREEN, arrowprops=dict(arrowstyle="->", color=GREEN, lw=0.8))
	U_cap = math.exp(L.A + L.B * math.log(L.R_CAP) + L.C * math.log(L.R_CAP) ** 2)
	ax[0].axvline(U_cap, color=WARM, lw=1.1, ls="--")
	ax[0].annotate("$f$ has to be continued linearly\nabove $r_{cap}$=25 Å; its own maximum\n"
		"is at 33 Å, where it would invert",
		xy=(U_cap, L.f_np(U_cap)), xytext=(0.40, 0.30), textcoords="axes fraction", fontsize=8,
		color=WARM, arrowprops=dict(arrowstyle="->", color=WARM, lw=0.8))
	ax[0].plot(U_AM, g(U_AM), "o", color=COOL, ms=4, zorder=6)
	ax[0].set_xscale("log"); ax[0].set_yscale("log")
	ax[0].set_xlabel("$U_{am}$"); ax[0].set_ylabel("predicted deviation (Å)")
	ax[0].set_title("The two directions of the same fit", fontsize=10)
	ax[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.0))

	ax[1].plot(x, gprime(x), color=INK, lw=2.1, label="$g'(U_{am})$: fitted directly")
	ax[1].plot(x, fprime(x), color=COOL, lw=1.8, ls="-.", label="$f'(U_{am})$: inverted")
	ax[1].set_xscale("log"); ax[1].set_yscale("log")
	ax[1].set_xlabel("$U_{am}$"); ax[1].set_ylabel("$dr/dU_{am}$ (Å)")
	ax[1].set_title("The derivative is the whole story: $f'$ diverges at the reference,\n"
		"$g'$ goes to zero there", fontsize=10)
	ax[1].annotate("$f' \\to \\infty$: one substitution\ncosts $e^{17}$ at $T_f$=0.0019",
		xy=(10, fprime(np.array([10.0]))[0]), xytext=(0.05, 0.12),
		textcoords="axes fraction", fontsize=8, color=COOL,
		arrowprops=dict(arrowstyle="->", color=COOL, lw=0.8))
	ax[1].legend(fontsize=8, loc="upper right")
	for z in ax:
		z.grid(alpha=0.25, lw=0.5)
	save(fig, "logrev_map")


def fig_response(a):
	Tf_f, Tf_r = fprime(U_AM) * T_AM, gprime(U_AM) * T_AM
	e_f = np.gradient(np.log(Tf_f), np.log(U_AM))
	e_r = np.gradient(np.log(Tf_r), np.log(U_AM))
	fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.6))
	ax[0].plot(U_AM, Tf_f, "d-.", color=COOL, lw=1.7, ms=5, label="inverted fit: $f'(U)\\,T_{am}$")
	ax[0].plot(U_AM, Tf_r, "o-", color=INK, lw=2.0, ms=5, label="direct fit: $g'(U)\\,T_{am}$")
	m = e_f < 0
	ax[0].plot(U_AM[m], Tf_f[m], "o", color=WARM, ms=9, mfc="none", mew=1.6, zorder=6,
		label="where the response FALLS with $U$ (unstable)")
	ax[0].set_xscale("log"); ax[0].set_yscale("log")
	ax[0].set_xlim(40, 6e4)
	ax[0].set_xlabel("$U_{am}$ of the sampled ensemble")
	ax[0].set_ylabel("$T_f^{*}$: the mapped temperature (Å)")
	ax[0].set_title("The dictionary. A horizontal line meets the dashed curve three times\n"
		"near $T_f\\approx0.0017$-$0.0022$, and the solid one exactly once", fontsize=10)
	ins = ax[0].inset_axes([0.46, 0.08, 0.5, 0.42])
	ins.plot(U_AM, Tf_f, "d-.", color=COOL, lw=1.4, ms=4)
	ins.plot(U_AM, Tf_r, "o-", color=INK, lw=1.6, ms=4)
	ins.axhline(0.0019, color=WARM, lw=1.0, ls=":")
	ins.annotate("$T_f$ = 0.0019", xy=(60, 0.00197), fontsize=7, color=WARM)
	ins.set_xscale("log"); ins.set_xlim(45, 2200); ins.set_ylim(4e-4, 2.6e-3)
	ins.tick_params(labelsize=6)
	ins.set_title("the cold end, zoomed", fontsize=7.5)
	ins.grid(alpha=0.2, lw=0.4)
	ax[0].legend(fontsize=8, loc="upper left")

	ax[1].axhline(0, color="k", lw=0.9, ls=":")
	ax[1].plot(T_AM, e_f, "d-.", color=COOL, lw=1.7, ms=5, label="inverted fit")
	ax[1].plot(T_AM, e_r, "o-", color=INK, lw=2.0, ms=5, label="direct fit")
	ax[1].fill_between([0.9, 2.0], -0.6, 0, color=WARM, alpha=0.18, zorder=0)
	ax[1].set_ylim(-0.6, 2.7)
	ax[1].annotate("unstable only at $T_{am}$ 1-2\n(the $q-1+1/p$ shortcut said 1-3)",
		xy=(1.35, -0.17), xytext=(0.05, 0.62), textcoords="axes fraction", fontsize=8,
		color=WARM, arrowprops=dict(arrowstyle="->", color=WARM, lw=0.8))
	ax[1].annotate("off scale: the inverted fit reaches +5.9 at\n$T_{am}$=1000, where its linear cap bites",
		xy=(0.97, 0.90), xycoords="axes fraction", fontsize=7.5, color=COOL, ha="right")
	ax[1].set_xscale("log")
	ax[1].set_xlabel("$T_{am}$ of the ladder")
	ax[1].set_ylabel("$d\\ln T_f^{*} / d\\ln U_{am}$")
	ax[1].set_title("Stability, computed exactly (not with the $q-1+1/p$ shortcut):\n"
		"the direct fit is stable everywhere", fontsize=10)
	ax[1].legend(fontsize=8, loc="lower right")
	for z in ax:
		z.grid(alpha=0.25, lw=0.5)
	save(fig, "logrev_response")


def fig_free_energy(a):
	x, Tam, Sc = entropy_curve()
	fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True)
	for who, mapfn, axis, title in (
			("inverted", L.f_np, ax[0], "The inverted fit: the reference is a minimum of its\n"
				"own at every $T_f$, with a barrier of tens of nats"),
			("direct", g, ax[1], "The direct fit: ONE minimum, which moves smoothly.\n"
				"Nothing is trapped and nothing coexists")):
		for Tf, col in zip([0.0013, 0.0016, 0.0018, 0.0021, 0.0025],
				[COOL, WARM, INK, GREEN, PLUM]):
			F = mapfn(x) / Tf - Sc
			axis.plot(x, F, color=col, lw=1.7, label=f"$T_f$ = {Tf:g} Å")
			sel = x > 40
			i = int(np.argmin(F[sel]))
			axis.plot([x[sel][i]], [F[sel][i]], "o", color=col, ms=5)
		axis.axvspan(1, 50, color=GREY, alpha=0.22, zorder=0)
		axis.set_xscale("log"); axis.set_xlim(1, 2e4)
		axis.set_xlabel("$U_{am}$")
		axis.set_title(title, fontsize=10)
		axis.grid(alpha=0.25, lw=0.5)
	ax[0].set_ylabel("$F(U) = $ energy$/T_f - S(U)$  (nats)")
	ax[0].set_ylim(-250, 520)
	ax[0].annotate("no continuum here: one substitution\nis already $U_{am}\\sim$10–30",
		xy=(7, 0), xytext=(0.03, 0.06), textcoords="axes fraction", fontsize=8, color="#4b5563")
	ax[1].legend(fontsize=8, loc="upper right")
	save(fig, "logrev_freeenergy")


def fig_decode(a):
	if not os.path.isfile(a.decode):
		print("no decode file; skipping logrev_decode"); return
	d = R.training_set(a)
	fits = {n: R.fit(n, d.U_am.to_numpy(), d.rmsd_ref.to_numpy())[0] for n in R.GFORMS}
	h = R.held_out(a.decode)
	hu, hr = h.uam.to_numpy(), h.rmsd_ref.to_numpy()
	fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.6))
	lim = [0.6, 16]
	ax[0].plot(lim, lim, color=GREY, lw=1.0, ls=":")
	for nm, pr, col, mk in (("direct fit $g$", R.GFORMS["logquad"][0](hu, *fits["logquad"]), INK, "o"),
			("inverted fit $f$ (what was sampled)", R.invert_forward(hu), COOL, "d")):
		ax[0].scatter(hr, pr, s=7, color=col, alpha=0.45, linewidths=0, marker=mk, label=nm)
	ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
	ax[0].set_xlabel("decoded deviation (Å)"); ax[0].set_ylabel("predicted deviation (Å)")
	ax[0].set_title(f"{len(h)} production frames, which no fit has seen", fontsize=10)
	ax[0].legend(fontsize=8, loc="upper left")

	for nm, pr, col, mk in (("direct fit $g$", R.GFORMS["logquad"][0](hu, *fits["logquad"]), INK, "o"),
			("inverted fit $f$", R.invert_forward(hu), COOL, "d")):
		for lab, grp in h.groupby("label"):
			i = h.index.get_indexer(grp.index)
			ax[1].plot([grp.rmsd_ref.mean()], [pr[i].mean() - grp.rmsd_ref.mean()], mk,
				color=col, ms=6, alpha=0.9)
		ax[1].plot([], [], mk, color=col, label=nm)
	ax[1].axhline(0, color="k", lw=0.9, ls=":")
	ax[1].set_xscale("log")
	ax[1].set_xlabel("chain mean of the decoded deviation (Å)")
	ax[1].set_ylabel("bias: predicted $-$ decoded (Å)")
	ax[1].set_title("Per chain: the inverted fit over-predicts by ~1 Å once unfolded", fontsize=10)
	ax[1].legend(fontsize=8, loc="upper left")
	for z in ax:
		z.grid(alpha=0.25, lw=0.5)
	save(fig, "logrev_decode")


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
	ap.add_argument("--decode", default=os.path.join(HERE, "energy_rmsd", "logquad_scores.csv"))
	ap.add_argument("--only", nargs="*", default=None)
	a = ap.parse_args()
	if a.extra is None:
		a.extra = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in
			("extra_scores.csv", "extra2_scores.csv", "extra3_scores.csv", "band40_scores.csv"))
			if os.path.isfile(x)]
	if a.random is None:
		a.random = sorted(glob.glob(os.path.join(HERE, "energy_rmsd", "matched_random*_scores.csv")))
	s, nat, rnd = load_frames(a)
	want = set(a.only) if a.only else None
	if want is None or "fit" in want:
		fig_fit(a, s, nat, rnd)
	if want is None or "predicted" in want:
		fig_predicted(a, s, nat, rnd)
	if want is None or "map" in want:
		fig_map(a)
	if want is None or "response" in want:
		fig_response(a)
	if want is None or "free" in want:
		fig_free_energy(a)
	if want is None or "decode" in want:
		fig_decode(a)


if __name__ == "__main__":
	main()
