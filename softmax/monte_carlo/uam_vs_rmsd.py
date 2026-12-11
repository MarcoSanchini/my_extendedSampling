"""
U_am (attention-map energy) against RMSD, on the PTEN ladder + hot sweep + random controls.

Supervisor's question (2026-12-10): how well does U_am track the decoded structure's RMSD, at
every temperature, and does the agreement get worse far from the reference sequence? Marco's
suspicion: a pooled "rho against Hamming distance" is confounded with temperature, because the
hot, nearly random chains are exactly the frames at large Hd. So this script reports the
correlation four ways, then a fifth with random sequences added:

  1  pooled          U_am vs RMSD over every sampled frame, all temperatures
  2  per T           one panel per temperature
  3  vs Hd           rho inside Hamming-distance bins, temperatures pooled, with the bin's
                     temperature make-up drawn underneath (the confound, made visible)
  4  vs Hd, per T    the same bins split by temperature: inside ONE bin, several temperatures
                     overlap, so a T effect and an Hd effect can be told apart
  5  with random     1 and 3 again with the random controls (uniform / shuffled / random
                     N-point mutants) and the hot sweep's random-start branch added

CPU only, from frames that are already scored (energy_vs_rmsd.py score):
  energy_rmsd/scores.csv                   ladder, T = 1 .. 16, 200 frames per chain
  pten1d5r_study/hot/scores.csv            hot sweep, T = 16 .. 1000, 100 frames per chain
                                           over the WHOLE chain: only frames past each chain's
                                           plateau (hot_sweep.plateau) are kept here
  energy_rmsd/controls_scores.csv          380 random controls
  energy_rmsd/extra_scores.csv             (optional) a later GPU top-up, see --extra

Two RMSD targets, both from the same ESM3 decode:
  rmsd_xtal  CA RMSD to the 1D5R crystal (what "RMSD" usually means; tiny range inside the
             sampled set, 1.98 A for the reference's own decode)
  rmsd_ref   CA RMSD to the reference sequence's OWN decode (non-circular, 4-5x the range)

Every figure carries Spearman rho; intervals are a 95% moving-block bootstrap inside each
chain (blocks tau_U long), because the frames are closer together than tau.

Usage (from softmax/monte_carlo):
  python uam_vs_rmsd.py                    # writes energy_rmsd/uam_vs_rmsd/
  python uam_vs_rmsd.py --extra energy_rmsd/extra_scores.csv
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from energy_vs_rmsd import spearman, partial_spearman  # noqa: E402

# Equilibrium verdict per temperature, from the two-start test (<U> of a reference-started and
# a homologue-started chain within 2 s.e., R-hat < 1.05). Source: equilibrium_status.csv of
# 2026-12-08 plus the push of 2026-12-09 17:19 (T=1 converged at 1.18M moves, T=64 window-
# limited, z = -1.3). Edit here when the verdict moves.
CONVERGED = {1, 2, 3, 4, 6, 8, 16, 24, 32, 48, 64}
SINGLE_START = {2.5, 5, 7}          # plateau test only (T=5: two reference seeds, no homologue)
NOT_CONVERGED = {1.5}
# T >= 96: reference branch only, and the random-start branch sits 23000-43000 higher in U until
# T = 1000 (README of pten1d5r_study/hot/plots): the reference branch is METASTABLE there.
CLASS_LABEL = {"converged": "converged (two starts agree)", "single": "single start (plateau test)",
	"open": "not converged yet", "metastable": "T >= 96: reference branch, metastable"}

TARGETS = {"rmsd_xtal": "CA RMSD to 1D5R crystal (A)", "rmsd_ref": "CA RMSD to reference's own decode (A)"}
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e8e8e8"
CONTROL = "#c2410c"                 # random sequences: one flat warm accent, never a ramp
POOLED = "#1a1a1a"


def t_class(T):
	if T in CONVERGED:
		return "converged"
	if T in SINGLE_START:
		return "single"
	if T in NOT_CONVERGED:
		return "open"
	return "metastable" if T >= 96 else "single"


# ----------------------------------------------------------------------------- data

def load(a):
	keep = ["label", "T", "chain", "move", "Hd", "tau_U", "spacing", "U_am", "rmsd_xtal", "rmsd_ref",
		"tm_xtal", "plddt"]
	# The structure-logit cross-entropy rides along in every scored file; the landscape figure
	# plots it beside U_am. Guarded in case an old scores.csv predates the column.
	if "U_ce_ref" in pd.read_csv(a.ladder, nrows=1).columns:
		keep = keep + ["U_ce_ref"]
	lad = pd.read_csv(a.ladder)
	lad = lad[lad.frame_id != "reference"][keep].copy()
	lad["source"] = "ladder"

	hot = pd.read_csv(a.hot)
	hot = hot[hot.frame_id != "reference"][keep].copy()
	hot["source"] = "sweep"
	# keep only frames past each sweep chain's plateau
	import hot_sweep
	start, ok = {}, {}
	for label, T, run, st, seed in hot_sweep.chains("all"):
		p = hot_sweep.plateau(run)
		if p is not None:
			start[label], ok[label] = p["plateau_at"], p["ok"]
	n0 = len(hot)
	hot = hot[[l in start and m >= start[l] for l, m in zip(hot.label, hot.move)]]
	# random-start chains: only where they passed their own plateau test
	hot = hot[[not l.endswith(".rnd") or ok[l] for l in hot.label]]
	print(f"hot sweep: kept {len(hot)} of {n0} frames past each chain's plateau")

	parts = [lad, hot]
	for path in a.extra or []:
		e = pd.read_csv(path)
		e = e[e.frame_id != "reference"][keep].copy()
		e["source"] = "extra"
		parts.append(e)
		print(f"extra: {len(e)} frames from {path}")
	d = pd.concat(parts, ignore_index=True).drop_duplicates(["label", "move"]).reset_index(drop=True)
	d["T"] = d["T"].astype(float)
	d["branch"] = np.where(d.label.str.endswith(".rnd"), "rnd", "ref")
	d["cls"] = [t_class(T) for T in d["T"]]

	c = pd.read_csv(a.controls)
	c = c[c.frame_id != "reference"][keep].copy()
	c["source"], c["branch"], c["cls"] = "control", "control", "control"
	c["T"] = np.nan
	c["tau_U"], c["spacing"] = 1.0, 1.0           # independent draws: each its own block
	samp = d[d.branch == "ref"].copy()
	rnd = d[d.branch == "rnd"].copy()
	return samp, rnd, c


# ----------------------------------------------------------------------------- statistics

def boot_idx(df, rng):
	idx = []
	for _, g in df.groupby("label"):
		ii = g.sort_values("move").index.to_numpy()
		n = len(ii)
		tau, sp = float(g.tau_U.iloc[0]), float(g.spacing.iloc[0])
		b = 1 if not (np.isfinite(tau) and np.isfinite(sp) and sp > 0) else int(max(1, min(n, round(tau / sp))))
		starts = rng.integers(0, n - b + 1, size=int(math.ceil(n / b)))
		idx.append(np.concatenate([ii[s:s + b] for s in starts])[:n])
	return np.concatenate(idx)


def rho_ci(df, x, y, n_boot, rng, z=None):
	f = (lambda q: partial_spearman(q[x], q[y], q[z])) if z else (lambda q: spearman(q[x], q[y]))
	est = f(df)
	if n_boot <= 0 or not np.isfinite(est) or len(df) < 8:
		return est, np.nan, np.nan
	bs = np.array([f(df.loc[boot_idx(df, rng)]) for _ in range(n_boot)])
	bs = bs[np.isfinite(bs)]
	if len(bs) < 20:
		return est, np.nan, np.nan
	return est, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def hd_bins(width):
	e = np.arange(0, 325 + width, width)
	e[-1] = max(e[-1], 325)
	return e


def gapped(b, col, width):
	"""x, y of a per-bin table with a NaN wherever bins are missing, so a line never bridges a gap."""
	x, y, last = [], [], None
	for lo, xm, v in zip(b.lo_edge, b.Hd_med, b[col]):
		if last is not None and lo - last > width:
			x.append(np.nan)
			y.append(np.nan)
		x.append(xm)
		y.append(v)
		last = lo
	return np.array(x, float), np.array(y, float)


def per_bin(df, target, edges, min_n, n_boot, rng):
	rows = []
	b = np.digitize(df.Hd, edges) - 1
	for k in range(len(edges) - 1):
		g = df[b == k]
		if len(g) < min_n:
			continue
		r, lo, hi = rho_ci(g, "U_am", target, n_boot, rng)
		rows.append(dict(lo_edge=edges[k], hi_edge=edges[k + 1], Hd_med=float(g.Hd.median()), n=len(g),
			n_chains=g.label.nunique(), rho=r, ci_lo=lo, ci_hi=hi,
			rho_Hd=spearman(g.Hd, g[target]), T_min=g["T"].min(), T_max=g["T"].max(),
			target_iqr=float(g[target].quantile(.75) - g[target].quantile(.25))))
	return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures

def setup():
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
		"ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
		"axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "legend.frameon": False,
		"legend.fontsize": 7})
	return plt


def t_cmap(Ts):
	import matplotlib
	from matplotlib.colors import LogNorm, ListedColormap
	cmap = ListedColormap(matplotlib.colormaps["Blues"](np.linspace(0.30, 0.98, 256)))
	return cmap, LogNorm(vmin=min(Ts), vmax=max(Ts))


def scatter_T(ax, d, target, cmap, norm):
	good = d.cls == "converged"
	ax.scatter(d.U_am[good], d[target][good], c=d["T"][good], cmap=cmap, norm=norm, s=4, lw=0, alpha=.7)
	ax.scatter(d.U_am[~good], d[target][~good], facecolors="none", edgecolors=cmap(norm(d["T"][~good])),
		s=7, lw=.5, alpha=.7)
	ax.set_xscale("symlog", linthresh=10)
	ax.set_xlabel("U_am (attention-map energy; symlog)")


def fmt_ci(r, lo, hi):
	return f"{r:+.2f}" + (f" [{lo:+.2f},{hi:+.2f}]" if np.isfinite(lo) else "")


def fig_pooled(samp, out, n_boot, rng):
	plt = setup()
	cmap, norm = t_cmap(samp["T"])
	fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
	rows = []
	conv = samp[samp.cls == "converged"]
	for ax, (t, lab) in zip(axs, TARGETS.items()):
		scatter_T(ax, samp, t, cmap, norm)
		ra = rho_ci(samp, "U_am", t, n_boot, rng)
		rc = rho_ci(conv, "U_am", t, n_boot, rng)
		rp = rho_ci(conv, "U_am", t, n_boot, rng, z="Hd")
		rh = rho_ci(conv, "Hd", t, n_boot, rng)
		ax.set_ylabel(lab)
		ax.set_title(f"Spearman rho(U_am, RMSD)\n  converged T  {fmt_ci(*rc)}    all T  {fmt_ci(*ra)}\n"
			f"  converged, partial given Hd  {fmt_ci(*rp)}\n  for scale, rho(Hd, RMSD)  {fmt_ci(*rh)}",
			loc="left", fontsize=7.5)
		for name, v, df in (("all", ra, samp), ("converged", rc, conv), ("converged|Hd", rp, conv),
				("Hd_vs_target_converged", rh, conv)):
			rows.append(dict(target=t, set=name, n=len(df), rho=v[0], ci_lo=v[1], ci_hi=v[2]))
	sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
	cb = fig.colorbar(sm, ax=axs, shrink=.85, pad=.01)
	cb.set_label("T  (filled: converged; hollow: single start / open / metastable)")
	fig.suptitle(f"U_am vs RMSD, every sampled frame past equilibration, T = 1 to 1000 "
		f"(n = {len(samp)}, {samp.label.nunique()} chains)", x=.01, ha="left", fontsize=9)
	fig.savefig(os.path.join(out, "1_pooled.png"), dpi=200)
	plt.close(fig)
	return pd.DataFrame(rows)


def equal_per_T(samp, n=None):
	"""The same number of frames at every temperature (default: the smallest count), spread evenly
	over each chain's equilibrium window and shared evenly between the chains of that T."""
	n = n or int(samp.groupby("T").size().min())
	keep = []
	for T, g in samp.groupby("T"):
		labs = sorted(g.label.unique())
		share = [n // len(labs) + (i < n % len(labs)) for i in range(len(labs))]
		for lab, k in zip(labs, share):
			h = g[g.label == lab].sort_values("move")
			k = min(k, len(h))
			keep.extend(h.index[np.unique(np.linspace(0, len(h) - 1, k).round().astype(int))])
	return samp.loc[keep], n


def fig_per_T(samp, target, out, n_boot, rng):
	samp, n_eq = equal_per_T(samp)
	plt = setup()
	Ts = sorted(samp["T"].unique())
	nc = 6
	nr = int(math.ceil(len(Ts) / nc))
	fig, axs = plt.subplots(nr, nc, figsize=(13, 2.15 * nr), constrained_layout=True)
	cmap, norm = t_cmap(Ts)
	rows = []
	for ax, T in zip(axs.flat, Ts):
		g = samp[samp["T"] == T]
		r = rho_ci(g, "U_am", target, n_boot, rng)
		rp = rho_ci(g, "U_am", target, n_boot, rng, z="Hd")
		cls = g.cls.iloc[0]
		col = cmap(norm(T))
		ax.scatter(g.U_am, g[target], s=5, lw=0, color=col, alpha=.75)
		ax.set_title(f"T={T:g}  rho {fmt_ci(*r)}\n|Hd {rp[0]:+.2f}  n={len(g)}  Hd {g.Hd.min()}-{g.Hd.max()}",
			loc="left", color=INK if cls == "converged" else "#b91c1c", fontsize=7.5)
		ax.tick_params(labelsize=6.5)
		rows.append(dict(target=target, T=T, cls=cls, n=len(g), n_chains=g.label.nunique(),
			Hd_min=int(g.Hd.min()), Hd_med=float(g.Hd.median()), Hd_max=int(g.Hd.max()),
			U_med=float(g.U_am.median()), target_med=float(g[target].median()),
			target_iqr=float(g[target].quantile(.75) - g[target].quantile(.25)),
			rho=r[0], ci_lo=r[1], ci_hi=r[2], rho_given_Hd=rp[0], rho_Hd=spearman(g.Hd, g[target])))
	for ax in list(axs.flat)[len(Ts):]:
		ax.axis("off")
	for ax in axs[:, 0]:
		ax.set_ylabel(TARGETS[target].split(" (")[0], fontsize=7)
	for ax in axs[-1, :]:
		ax.set_xlabel("U_am", fontsize=7)
	fig.suptitle(f"U_am vs {TARGETS[target]} per temperature; Spearman rho with 95% block-bootstrap CI, "
		f"and partial given Hd. {n_eq} frames per temperature. Red title = not a two-start-converged temperature.", x=.01, ha="left", fontsize=9)
	fig.savefig(os.path.join(out, f"2_per_T_{target}.png"), dpi=170)
	plt.close(fig)
	return pd.DataFrame(rows)


def fig_vs_hd(samp, out, edges, min_n, n_boot, rng):
	w = edges[1] - edges[0]
	plt = setup()
	fig, axs = plt.subplots(2, 2, figsize=(10, 5.6), height_ratios=[2.2, 1], sharex=True, constrained_layout=True)
	conv = samp[samp.cls == "converged"]
	Ts = sorted(samp["T"].unique())
	cmap, norm = t_cmap(Ts)
	tabs = []
	for j, t in enumerate(TARGETS):
		ax = axs[0, j]
		for df, name, ls, mk in ((samp, "all sampled", "--", "o"), (conv, "converged T only", "-", "s")):
			b = per_bin(df, t, edges, min_n, n_boot, rng)
			b.insert(0, "set", name)
			b.insert(0, "target", t)
			tabs.append(b)
			ax.fill_between(gapped(b, 'ci_lo', w)[0], gapped(b, 'ci_lo', w)[1], gapped(b, 'ci_hi', w)[1], color=POOLED, alpha=.08, lw=0)
			ax.plot(*gapped(b, "rho", w), ls=ls, marker=mk, ms=4, color=POOLED, lw=1.5, label=f"rho(U_am, RMSD), {name}")
			if name == "converged T only":
				ax.plot(*gapped(b, "rho_Hd", w), ls=":", marker=".", color=MUTED, lw=1,
					label="rho(Hd, RMSD) inside the same bin")
				for x, y, n in zip(b.Hd_med, b.rho, b.n):
					ax.annotate(f"{y:+.2f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center",
						fontsize=6, color=INK)
		r_all = spearman(conv.U_am, conv[t])
		ax.axhline(r_all, color=MUTED, lw=.8, ls="-.")
		ax.text(2, r_all, f" pooled, no binning: {r_all:+.2f}", va="bottom", fontsize=6.5, color=MUTED)
		ax.axhline(0, color=MUTED, lw=.6)
		ax.set_ylim(-.6, 1.02)
		ax.set_title(TARGETS[t], loc="left")
		ax.set_ylabel(f"Spearman rho in Hd bin (width {edges[1] - edges[0]})")
		if j == 0:
			ax.legend(loc="lower left")
		# the confound: which temperatures fill each bin
		ax2 = axs[1, j]
		b_idx = np.digitize(samp.Hd, edges) - 1
		M = np.zeros((len(Ts), len(edges) - 1))
		for k in range(len(edges) - 1):
			g = samp[b_idx == k]
			for i, T in enumerate(Ts):
				M[i, k] = (g["T"] == T).sum()
		M = M / np.maximum(M.sum(0, keepdims=True), 1)
		for i, T in enumerate(Ts):
			for k in range(len(edges) - 1):
				if M[i, k] > 0:
					ax2.scatter((edges[k] + edges[k + 1]) / 2, i, s=60 * M[i, k] + 2, color=cmap(norm(T)), lw=0)
		ax2.set_yticks(range(len(Ts)))
		ax2.set_yticklabels([f"{T:g}" for T in Ts], fontsize=5.5)
		ax2.set_ylabel("T in the bin\n(dot = share)")
		ax2.set_xlabel("Hamming distance to the reference")
		ax2.grid(False)
	fig.suptitle("Does U_am predict RMSD worse far from the reference? rho inside Hamming-distance bins, "
		"temperatures pooled. Bottom: which temperatures populate each bin.", x=.01, ha="left", fontsize=9)
	fig.savefig(os.path.join(out, "3_rho_vs_hd.png"), dpi=200)
	plt.close(fig)
	return pd.concat(tabs, ignore_index=True)


def fig_vs_hd_per_T(samp, out, edges, min_n, n_boot, rng):
	w = edges[1] - edges[0]
	plt = setup()
	fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
	Ts = sorted(samp["T"].unique())
	cmap, norm = t_cmap(Ts)
	conv = samp[samp.cls == "converged"]
	tabs = []
	for ax, t in zip(axs, TARGETS):
		pooled = per_bin(samp, t, edges, min_n, 0, rng)
		ax.plot(*gapped(pooled, "rho", w), color=POOLED, lw=2.2, alpha=.35, label="all T pooled in the same bin (fig. 3)")
		for T in Ts:
			g = samp[samp["T"] == T]
			b = per_bin(g, t, edges, min_n, n_boot, rng)
			whole = spearman(g.U_am, g[t])
			tabs.append(dict(target=t, T=T, cls=g.cls.iloc[0], Hd_med=float(g.Hd.median()), n=len(g),
				rho_whole_T=whole, bins=len(b)))
			col = cmap(norm(T))
			filled = g.cls.iloc[0] == "converged"
			ax.scatter([g.Hd.median()], [whole], marker="D", s=26, color=col if filled else "white",
				edgecolors=col, lw=1, zorder=3)
			if len(b):
				b.insert(0, "T", T)
				b.insert(0, "target", t)
				tabs.append(b.assign(kind="bin"))
				ax.plot(*gapped(b, "rho", w), "-o", ms=3, lw=1, color=col, alpha=.9)
				ax.vlines(b.Hd_med, b.ci_lo, b.ci_hi, color=col, lw=.6, alpha=.5)
			if T in (1, 2, 4, 8, 16, 64, 1000) or (T >= 96 and T == max(Ts)):
				ax.annotate(f"T={T:g}", (g.Hd.median(), whole), textcoords="offset points", xytext=(4, 4),
					fontsize=6, color=INK)
		ax.axhline(0, color=MUTED, lw=.6)
		ax.set_ylim(-.8, 1.02)
		ax.set_xlabel("Hamming distance to the reference")
		ax.set_ylabel("Spearman rho(U_am, RMSD)")
		ax.set_title(TARGETS[t], loc="left")
	axs[0].plot([], [], "-o", color=MUTED, ms=3, lw=1, label=f"one T, inside Hd bins (n >= {min_n}), 95% CI")
	axs[0].scatter([], [], marker="D", color=MUTED, label="one T, all its frames (at its median Hd)")
	axs[0].legend(loc="lower left")
	sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
	fig.colorbar(sm, ax=axs, shrink=.85, pad=.01).set_label("T (hollow diamond: not two-start converged)")
	fig.suptitle("The same bins split by temperature. Where two temperatures share an Hd bin, their rho can "
		"be compared at fixed distance.", x=.01, ha="left", fontsize=9)
	fig.savefig(os.path.join(out, "4_rho_vs_hd_per_T.png"), dpi=200)
	plt.close(fig)
	rows = [r for r in tabs if isinstance(r, dict)]
	bins = [r for r in tabs if isinstance(r, pd.DataFrame)]
	return pd.DataFrame(rows), (pd.concat(bins, ignore_index=True) if bins else pd.DataFrame())


def fig_with_random(samp, rnd, ctrl, out, edges, min_n, n_boot, rng):
	w = edges[1] - edges[0]
	plt = setup()
	fig, axs = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
	cmap, norm = t_cmap(samp["T"])
	rand = pd.concat([ctrl, rnd], ignore_index=True)
	every = pd.concat([samp, rand], ignore_index=True)
	rows, tabs = [], []
	for j, t in enumerate(TARGETS):
		ax = axs[0, j]
		scatter_T(ax, samp, t, cmap, norm)
		mut = ctrl[ctrl.label.str.startswith("mut")]
		oth = ctrl[~ctrl.label.str.startswith("mut")]
		ax.scatter(mut.U_am, mut[t], s=7, lw=0, color=CONTROL, alpha=.75, label="random N-point mutants (N 10-324)")
		ax.scatter(oth.U_am, oth[t], s=14, marker="^", lw=0, color=CONTROL, label="uniform random / shuffled")
		ax.scatter(rnd.U_am, rnd[t], s=9, marker="s", facecolors="none", edgecolors=CONTROL, lw=.5, alpha=.6,
			label="hot sweep, random-start chains")
		res = {}
		for name, df in (("sampled", samp), ("random only", rand), ("sampled + random", every)):
			res[name] = rho_ci(df, "U_am", t, n_boot, rng)
			rows.append(dict(target=t, set=name, n=len(df), rho=res[name][0], ci_lo=res[name][1], ci_hi=res[name][2],
				rho_given_Hd=partial_spearman(df.U_am, df[t], df.Hd)))
		ax.set_title(f"rho: sampled {fmt_ci(*res['sampled'])}   random only {res['random only'][0]:+.2f}\n"
			f"sampled + random {fmt_ci(*res['sampled + random'])}   (given Hd "
			f"{partial_spearman(every.U_am, every[t], every.Hd):+.2f})", loc="left")
		ax.set_ylabel(TARGETS[t])
		if j == 0:
			ax.legend(loc="upper left", fontsize=6.5)
		ax = axs[1, j]
		for df, name, col, ls in ((samp, "sampled only", POOLED, "-"), (every, "sampled + random", CONTROL, "-"),
				(rand, "random only", CONTROL, ":")):
			b = per_bin(df, t, edges, min_n, n_boot, rng)
			b.insert(0, "set", name)
			b.insert(0, "target", t)
			tabs.append(b)
			ax.fill_between(gapped(b, 'ci_lo', w)[0], gapped(b, 'ci_lo', w)[1], gapped(b, 'ci_hi', w)[1], color=col, alpha=.08, lw=0)
			ax.plot(*gapped(b, "rho", w), ls=ls, marker="o", ms=3.5, color=col, lw=1.4, label=name)
			if name == "sampled + random":
				for x, y in zip(b.Hd_med, b.rho):
					ax.annotate(f"{y:+.2f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center",
						fontsize=6, color=INK)
		ax.axhline(0, color=MUTED, lw=.6)
		ax.set_ylim(-.6, 1.05)
		ax.set_xlabel("Hamming distance to the reference")
		ax.set_ylabel(f"Spearman rho(U_am, RMSD) in Hd bin")
		if j == 0:
			ax.legend(loc="lower left")
	fig.suptitle("With random sequences added: 380 random controls (orange dots/triangles) and the hot sweep's "
		"random-start chains (orange squares).", x=.01, ha="left", fontsize=9)
	fig.savefig(os.path.join(out, "5_with_random.png"), dpi=200)
	plt.close(fig)
	return pd.DataFrame(rows), pd.concat(tabs, ignore_index=True)


# ----------------------------------------------------------------------------- main

def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--ladder", default=os.path.join(HERE, "energy_rmsd", "scores.csv"))
	ap.add_argument("--hot", default=os.path.join(HERE, "pten1d5r_study", "hot", "scores.csv"))
	ap.add_argument("--controls", default=os.path.join(HERE, "energy_rmsd", "controls_scores.csv"))
	ap.add_argument("--extra", nargs="*", default=None,
		help="further scored frame sets (default: energy_rmsd/extra_scores.csv when it exists -- the GPU top-up "
			"of energy_rmsd/extra_frames.tsv: homologue-started chains T=2-64, T=700, and T=1 at 595-700k)")
	ap.add_argument("--out", default=os.path.join(HERE, "energy_rmsd", "uam_vs_rmsd"))
	ap.add_argument("--bin", type=int, default=20, help="Hamming-distance bin width")
	ap.add_argument("--min-n", type=int, default=30, help="fewest frames for a bin's rho")
	ap.add_argument("--n-boot", type=int, default=300)
	ap.add_argument("--seed", type=int, default=0)
	a = ap.parse_args()
	if a.extra is None:
		a.extra = [x for x in (os.path.join(HERE, "energy_rmsd", f) for f in ("extra_scores.csv", "extra2_scores.csv", "extra3_scores.csv", "band40_scores.csv"))
			if os.path.isfile(x)]
	os.makedirs(a.out, exist_ok=True)
	rng = np.random.default_rng(a.seed)
	samp, rnd, ctrl = load(a)
	print(f"sampled (reference branch) {len(samp)} frames, {samp.label.nunique()} chains, "
		f"T = {', '.join(f'{T:g}' for T in sorted(samp['T'].unique()))}")
	print(f"random-start chains {len(rnd)} frames; controls {len(ctrl)}")
	edges = hd_bins(a.bin)

	pooled = fig_pooled(samp, a.out, a.n_boot, rng)
	perT = pd.concat([fig_per_T(samp, t, a.out, a.n_boot, rng) for t in TARGETS], ignore_index=True)
	# figure 3 (rho vs Hd, pooled) is superseded by plot_rho_vs_hd_merged.py
	whole, cells = fig_vs_hd_per_T(samp, a.out, edges, a.min_n, a.n_boot, rng)
	wr, wr_bins = fig_with_random(samp, rnd, ctrl, a.out, edges, a.min_n, a.n_boot, rng)

	pooled.to_csv(os.path.join(a.out, "1_pooled.csv"), index=False)
	perT.to_csv(os.path.join(a.out, "2_per_T.csv"), index=False)
	cells.to_csv(os.path.join(a.out, "4_rho_vs_hd_per_T_cells.csv"), index=False)
	wr.to_csv(os.path.join(a.out, "5_with_random.csv"), index=False)
	wr_bins.to_csv(os.path.join(a.out, "5_with_random_bins.csv"), index=False)

	pd.set_option("display.width", 200)
	print("\n== 1 pooled\n" + pooled.round(3).to_string(index=False))
	print("\n== 2 per T\n" + perT[["target", "T", "cls", "n", "Hd_med", "target_med", "target_iqr", "rho", "ci_lo",
		"ci_hi", "rho_given_Hd", "rho_Hd"]].round(3).to_string(index=False))
	if len(cells):
		print("\n== 4 cells (T x Hd bin)\n" + cells[["target", "T", "lo_edge", "n", "rho", "ci_lo", "ci_hi",
			"target_iqr"]].round(3).to_string(index=False))
	print("\n== 5 with random\n" + wr.round(3).to_string(index=False))
	print("\n" + wr_bins[["target", "set", "lo_edge", "n", "rho", "ci_lo", "ci_hi"]].round(3).to_string(index=False))
	print(f"\nfigures and tables -> {a.out}")


if __name__ == "__main__":
	main()
