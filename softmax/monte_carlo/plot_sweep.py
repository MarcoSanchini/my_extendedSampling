"""
Figures for the whole PTEN temperature ladder, T = 1 to 1000: the protein G metric suite (energy,
Hamming distance from the reference, acceptance, and from decoded frames RMSD, TM, pLDDT and Rg),
the same quantities against temperature, and the equilibrium Hamming distributions.

Two kinds of chain feed it, and where each one's equilibrium begins is decided differently:
  ladder  T = 1 to 16, reference starts, the long chains of 2026-11-12 to 11-25. Equilibrium from
          the t_eq measured by R-hat between two chains (T_EQ below; the hot-started warm/ chains
          by their own U trace).
  sweep   hot_sweep.py's chains, T = 16 to 1000, a reference start everywhere and a random start
          where one was run. Equilibrium from that chain's own plateau test (hot_sweep.plateau:
          MSER cut, Geweke, enough tau past it). A chain that has not passed is still drawn,
          and marked "not equilibrated" in every legend it appears in.

Decoded metrics come from energy_vs_rmsd.py `score` CSVs (--scores, any number). Their frames
are matched to chains by label: the ladder's own labels (T16, T16.c1, ...) from
energy_rmsd/scores.csv, and the sweep's (T64.ref, T64.rnd, ...) from hot_sweep.py frames. Only
frames at or after a chain's equilibrium start enter the temperature plots; the traces show all.

Figures, into --out-dir:
  sweep_traces.png        U, Hd and acceptance against move for every sweep chain
  sweep_decoded_vs_time.png  RMSD to 1D5R, TM, pLDDT and Rg against move, every sweep chain
  vs_T.png                every quantity against T, the whole ladder, both branches
  hd_distributions.png    Hd to the reference and pairwise Hamming distance of equilibrium
                          sequences, one row per temperature
  chains/<label>.png      one chain at a time, protein G style: raw, cumulative and rolling mean

Usage, from softmax/monte_carlo:
    python plot_sweep.py --scores energy_rmsd/scores.csv pten1d5r_study/hot/scores.csv \\
        --out-dir pten1d5r_study/hot/plots
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap, LogNorm

MONTE_CARLO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MONTE_CARLO_DIR)
STUDY = "pten1d5r_study"
L = 324

# Measured t_eq of the reference-started ladder (R-hat on U and Hd_to_ref, both chains) and of
# urano's two hot-started chains (their own U trace, 2026-11-24). Same numbers as
# compare_ladder.sh and docs/pten_k_sites_explained.md 5.2.
T_EQ = {"1": 180000, "1.5": 140000, "2": 440000, "2.5": 80000, "3": 100000, "4": 220000, "5": 100000,
	"6": 80000, "7": 40000, "8": 120000, "16": 60000}
LADDER_DIR = {"1": "equil_ref", "1.5": "equil_ref", "2": "equil_ref", "4": "equil_ref", "8": "equil_ref",
	"16": "equil_ref", "3": "equil", "5": "equil", "6": "equil", "2.5": "warm", "7": "warm"}

# Colour does one job per figure. Temperature, an ordered magnitude, takes the one-hue blue ramp
# (steps 250-700 of the validated reference palette: 250 is the lightest that still clears 2:1 on
# white). The two starts, an identity, take categorical slots 1 and 2 and ALSO differ in line
# style and marker fill, so neither channel carries identity alone.
RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac",
	"#0f4a96", "#0e3d7e"]
T_CMAP = LinearSegmentedColormap.from_list("T", RAMP)
# Categorical slots 1, 2 and 3 of the validated palette, in fixed order. The three together
# pass the all-pairs CVD and normal-vision floors in light mode (worst dE 12.6 and 23.0);
# orange and aqua sit below 3:1 on white, so the legend and the dash patterns carry the
# identity as well as the colour.
REF_C, RND_C, HOM_C = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {"ref": dict(ls="-", color=REF_C, label="reference start"),
	"rnd": dict(ls="--", color=RND_C, label="random start"),
	# The homologue start is a third identity, so it takes the third categorical slot and
	# its own dash pattern; the dash matters because the three are read against each other
	# in print and by colour-blind readers.
	"hom": dict(ls="-.", color=HOM_C, label="homologue start")}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
	"ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
	"axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.5,
	"figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight"})


class Chain:
	def __init__(self, label, T, branch, group, run, eq_start, eq_ok, note=""):
		self.label, self.T, self.branch, self.group, self.run = label, T, branch, group, run
		self.eq_start, self.eq_ok, self.note = eq_start, eq_ok, note
		self._d = None

	@property
	def d(self):
		if self._d is None:
			from analyze_nsites import data_file, read_data
			self._d = read_data(data_file(self.run))
		return self._d

	@property
	def Tf(self):
		return float(self.T)

	def eq(self):
		return self.d["move"] >= self.eq_start


def ladder_chains():
	out = []
	for T, sub in LADDER_DIR.items():
		for c in (0, 1):
			run = os.path.join(MONTE_CARLO_DIR, STUDY, sub, f"T{T}", f"chain{c}")
			if not os.path.isdir(run):
				continue
			out.append(Chain(f"T{T}" + ("" if c == 0 else ".c1"), T, "ref", "ladder", run, T_EQ[T], True))
	return out


def alt_chains(min_eq, k_tau):
	"""The homologue-started chains in alt_ref/. Their equilibrium start is their own MSER
	cut, as for the sweep: a homologue chain relaxes DOWNWARD in U, so the ladder's t_eq,
	measured on chains relaxing upward from the reference, does not apply to them."""
	import hot_sweep
	out = []
	for T, rows in hot_sweep.all_chains().items():
		for label, run, kind in rows:
			if kind != "hom":
				continue
			p = hot_sweep.plateau(run, min_eq, k_tau)
			if p is None:
				continue
			out.append(Chain(f"T{T}.hom", T, "hom", "alt", run, p["plateau_at"], p["ok"],
				"" if p["ok"] else p["why"]))
	return sorted(out, key=lambda c: c.Tf)


def ladder_target(T):
	"""The reference-started chain's equilibrium <U> and <Hd> at this temperature, which is
	what a homologue chain has to arrive at. None if the ladder has no chain there."""
	from analyze_nsites import data_file, read_data
	key = f"{float(T):g}"
	if key not in LADDER_DIR:
		return None
	run = os.path.join(MONTE_CARLO_DIR, STUDY, LADDER_DIR[key], f"T{key}", "chain0")
	path = data_file(run) if os.path.isdir(run) else None
	if path is None:
		return None
	d = read_data(path)
	k = d["move"] >= T_EQ[key]
	if k.sum() < 100:
		return None
	return float(d["U"][k].mean()), float(d["Hd"][k].mean())


def sweep_chains(min_eq, k_tau):
	import hot_sweep
	out = []
	for label, T, run, start, seed in hot_sweep.chains("all"):
		p = hot_sweep.plateau(run, min_eq, k_tau)
		if p is None:
			continue
		out.append(Chain(label, T, "ref" if start == "reference" else "rnd", "sweep", run, p["plateau_at"], p["ok"],
			"" if p["ok"] else p["why"]))
	return out


def read_scores(paths, chains):
	"""Decoded frames, each tagged with its chain and whether it is at equilibrium."""
	by_label = {c.label: c for c in chains}
	frames = []
	for p in paths:
		if not os.path.isfile(p):
			print(f"[skip] {p} not found")
			continue
		df = pd.read_csv(p, dtype={"T": str})
		df = df[df.label.isin(by_label)].copy()
		if "rg_ca" not in df:
			df["rg_ca"] = np.nan
		frames.append(df)
	if not frames:
		return pd.DataFrame(columns=["label", "move", "rmsd_xtal", "tm_xtal", "plddt", "rg_ca", "at_eq"])
	df = pd.concat(frames, ignore_index=True)
	df["at_eq"] = [m >= by_label[l].eq_start for l, m in zip(df.label, df.move)]
	return df


def rolling(x, w):
	w = max(1, min(w, len(x)))
	c = np.cumsum(np.insert(np.asarray(x, float), 0, 0))
	r = (c[w:] - c[:-w]) / w
	return np.concatenate([np.full(w - 1, np.nan), r])


def t_color(T, Ts):
	norm = LogNorm(min(Ts), max(Ts))
	return T_CMAP(norm(T)) if max(Ts) > min(Ts) else REF_C


def t_legend(ax, Ts, title="T", starts=("ref", "rnd")):
	"""Temperature swatches, plus a line-style key for whichever starts the figure shows.
	`starts` is explicit because a figure with only one kind of start must not claim two."""
	from matplotlib.lines import Line2D
	h = [Line2D([], [], color=t_color(float(T), Ts), lw=2) for T in sorted(set(Ts))]
	h += [Line2D([], [], color=INK2, ls=STYLE[k]["ls"], lw=1.5) for k in starts]
	labs = [f"{T:g}" for T in sorted(set(Ts))] + [STYLE[k]["label"] for k in starts]
	ax.legend(h, labs, title=title, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, title_fontsize=8)


# ----------------------------------------------------------------------------- figures

def fig_sweep_traces(chains, out, window):
	sw = [c for c in chains if c.group == "sweep"]
	if not sw:
		return
	Ts = [c.Tf for c in sw]
	fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
	for c in sorted(sw, key=lambda c: (c.Tf, c.branch)):
		m, col, ls = c.d["move"], t_color(c.Tf, Ts), STYLE[c.branch]["ls"]
		axes[0].plot(m, rolling(c.d["U"], window), color=col, ls=ls, lw=1.3)
		axes[1].plot(m, rolling(c.d["Hd"], window), color=col, ls=ls, lw=1.3)
		axes[2].plot(m, rolling(c.d["acc"], max(window, 2000)), color=col, ls=ls, lw=1.3)
		i = np.searchsorted(m, c.eq_start)
		if c.eq_ok and i < len(m):
			axes[0].plot(m[i], rolling(c.d["U"], window)[max(i, window - 1)], "o", ms=5, color=col,
				mfc=col if c.branch == "ref" else "white", mew=1.3)
	axes[0].set_yscale("log")
	axes[0].set_ylabel(f"U  (rolling mean, {window} moves)")
	axes[1].set_ylabel("Hd to the reference")
	axes[1].axhline(L * 0.95, color=INK2, ls=":", lw=1)
	axes[1].set_title("Dotted: a random sequence, 95% different from the reference", loc="left", fontsize=8,
		color=INK2)
	axes[2].set_ylabel(f"acceptance  (rolling, {max(window, 2000)} moves)")
	axes[2].set_xlabel("move")
	axes[0].set_title("The hot sweep: every chain against time. A dot marks where its plateau test says "
		"equilibrium begins.", loc="left", fontsize=9, color=INK)
	t_legend(axes[1], Ts)
	fig.savefig(os.path.join(out, "sweep_traces.png"))
	plt.close(fig)


DECODED = [("rmsd_xtal", "CA RMSD to 1D5R (A)"), ("tm_xtal", "TM-score to 1D5R"), ("plddt", "mean pLDDT"),
	("rg_ca", "Rg over the CA atoms (A)")]


def ref_lines(ax, col, base, rand):
	if col in base:
		ax.axhline(base[col], color=INK2, ls="--", lw=1)
	if col in rand:
		ax.axhline(rand[col], color=INK2, ls=":", lw=1)


def fig_decoded_vs_time(chains, sc, out, base, rand):
	sw = {c.label: c for c in chains if c.group == "sweep"}
	s = sc[sc.label.isin(sw)]
	if s.empty:
		print("[skip] sweep_decoded_vs_time: no decoded frames for the sweep chains yet")
		return
	Ts = [c.Tf for c in sw.values()]
	fig, axes = plt.subplots(len(DECODED), 1, figsize=(9, 2.3 * len(DECODED)), sharex=True)
	for ax, (col, name) in zip(axes, DECODED):
		for lab, g in s.groupby("label"):
			c = sw[lab]
			g = g.sort_values("move")
			ax.plot(g.move, g[col], color=t_color(c.Tf, Ts), ls=STYLE[c.branch]["ls"], lw=1.2,
				marker="o", ms=2.5, mfc=t_color(c.Tf, Ts) if c.branch == "ref" else "white")
		ref_lines(ax, col, base, rand)
		ax.set_ylabel(name)
	axes[0].set_title("Decoded structure against time. Dashed grey: the reference's own decode; dotted grey: "
		"a uniform random sequence.", loc="left", fontsize=9, color=INK)
	axes[-1].set_xlabel("move")
	t_legend(axes[1], Ts)
	fig.savefig(os.path.join(out, "sweep_decoded_vs_time.png"))
	plt.close(fig)


def per_chain_stats(chains):
	rows = []
	for c in chains:
		e = c.eq()
		if e.sum() < 10:
			continue
		U = c.d["U"][e]
		rows.append({"label": c.label, "T": c.Tf, "branch": c.branch, "group": c.group, "ok": c.eq_ok,
			"U": U.mean(), "Hd": c.d["Hd"][e].mean(), "acc": c.d["acc"][e].mean(),
			"C": U.var() / c.Tf ** 2, "n": int(e.sum())})
	return pd.DataFrame(rows)


def fig_vs_T(chains, sc, out, base, rand):
	st = per_chain_stats(chains)
	if st.empty:
		return
	dec = sc[sc["at_eq"]] if not sc.empty else sc
	lab2 = {c.label: c for c in chains}
	panels = [("U", "<U>", True), ("Hd", "<Hd> to the reference", False), ("C", "Var(U) / T^2", True),
		("acc", "acceptance", False)] + [(c, n, False) for c, n in DECODED]
	fig, axes = plt.subplots(2, 4, figsize=(15, 7))
	for ax, (col, name, logy) in zip(axes.flat, panels):
		for br in ("ref", "rnd"):
			kw = STYLE[br]
			if col in st:
				g = st[st.branch == br]
				if g.empty:
					continue
				ok, bad = g[g.ok], g[~g.ok]
				ax.plot(ok["T"], ok[col], "o" if br == "ref" else "s", color=kw["color"], ms=5,
					mfc=kw["color"] if br == "ref" else "white", mew=1.3, ls="none")
				if len(bad):
					ax.plot(bad["T"], bad[col], "x", color=kw["color"], ms=6, mew=1.3, ls="none")
				mean = g.groupby("T")[col].mean()
				ax.plot(mean.index, mean.values, color=kw["color"], ls=kw["ls"], lw=1.2)
			elif not dec.empty:
				d = dec[[lab2[l].branch == br for l in dec.label]]
				d = d.assign(Tf=[lab2[l].Tf for l in d.label]).dropna(subset=[col])
				if d.empty:
					continue
				q = d.groupby("Tf")[col].quantile([0.25, 0.5, 0.75]).unstack()
				# a temperature counts as equilibrated if any chain of this branch there passed
				okT = {T for T in q.index if any(lab2[l].eq_ok for l in d.label[d.Tf == T].unique())}
				good = q[[T in okT for T in q.index]]
				bad = q[[T not in okT for T in q.index]]
				ax.errorbar(good.index, good[0.5], yerr=[good[0.5] - good[0.25], good[0.75] - good[0.5]],
					fmt="o" if br == "ref" else "s", color=kw["color"], mfc=kw["color"] if br == "ref" else "white",
					ms=5, mew=1.3, lw=1, capsize=0)
				if len(bad):
					ax.errorbar(bad.index, bad[0.5], yerr=[bad[0.5] - bad[0.25], bad[0.75] - bad[0.5]], fmt="x",
						color=kw["color"], ms=6, mew=1.3, lw=1, capsize=0)
				ax.plot(q.index, q[0.5], color=kw["color"], ls=kw["ls"], lw=1.2)
		if col in [c for c, _ in DECODED]:
			ref_lines(ax, col, base, rand)
		ax.set_xscale("log")
		ax.set_xlim(0.8, 1300)
		ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10))
		ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
		ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
		if logy:
			ax.set_yscale("log")
		ax.axvline(16, color=GRID, lw=3, zorder=0)
		ax.set_title(name, loc="left", fontsize=9, color=INK)
		ax.set_xlabel("T")
	from matplotlib.lines import Line2D
	h = [Line2D([], [], color=REF_C, marker="o", ls="-", ms=5), Line2D([], [], color=RND_C, marker="s",
		mfc="white", ls="--", ms=5), Line2D([], [], color=INK2, marker="x", ls="none", ms=6),
		Line2D([], [], color=INK2, ls="--", lw=1), Line2D([], [], color=INK2, ls=":", lw=1)]
	fig.legend(h, ["reference start", "random start", "chain not equilibrated (single-chain test)",
		"the reference's own decode", "uniform random sequence"], loc="lower center", ncol=5,
		bbox_to_anchor=(0.5, -0.03))
	fig.suptitle("The ladder from T = 1 to the hot sweep. Left of the grey band (T = 16): equilibrium by R-hat "
		"between two chains; right of it: by each chain's own plateau test. Decoded panels: median and "
		"interquartile range of the equilibrium frames.", x=0.01, ha="left", fontsize=9, color=INK)
	fig.tight_layout(rect=(0, 0.03, 1, 0.95))
	fig.savefig(os.path.join(out, "vs_T.png"))
	plt.close(fig)
	st.sort_values(["T", "branch", "label"]).to_csv(os.path.join(out, "vs_T_chains.csv"), index=False)
	if not dec.empty:
		g = dec.assign(Tf=[lab2[l].Tf for l in dec.label], branch=[lab2[l].branch for l in dec.label])
		agg = g.groupby(["Tf", "branch"])[[c for c, _ in DECODED]].median().reset_index()
		agg.to_csv(os.path.join(out, "vs_T_decoded_medians.csv"), index=False)


def fig_hd_distributions(chains, out, n_seq, seed):
	"""One row per temperature. Left: Hd to the reference over every equilibrium move. Right:
	pairwise Hamming distance between n_seq equilibrium sequences evenly spread over the window,
	replayed from data.dat (the protein G p(q) plot, as a distance)."""
	from energy_vs_rmsd import replay
	from analyze_nsites import read_start
	use = [c for c in chains if c.eq().sum() >= 10]
	Ts = sorted({c.Tf for c in use})
	if not Ts:
		return
	fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(Ts) + 1.6), sharey=True)
	bins = np.arange(0, L + 2) - 0.5
	rng = np.random.default_rng(seed)
	for k, T in enumerate(Ts):
		y0 = k
		for c in [c for c in use if c.Tf == T]:
			e = c.eq()
			kw = STYLE[c.branch]
			col = t_color(T, Ts) if c.branch == "ref" else RND_C
			h, _ = np.histogram(c.d["Hd"][e], bins=bins, density=True)
			hs = h / h.max() * 0.9 if h.max() > 0 else h
			x = np.arange(0, L + 1)
			if c.branch == "ref":
				axes[0].fill_between(x, y0, y0 + hs, step="mid", color=col, alpha=0.35, lw=0)
			axes[0].step(x, y0 + hs, where="mid", color=col, ls=kw["ls"], lw=1)
			# pairwise distances among evenly spaced equilibrium states
			moves = c.d["move"][e]
			want = np.unique(np.linspace(moves[0], moves[-1], n_seq).round().astype(int))
			seqs, _ = replay(c.d, read_start(c.run), [int(m) for m in want])
			S = np.array([np.frombuffer(s.encode(), np.uint8) for s in seqs.values()])
			i, j = np.triu_indices(len(S), 1)
			if len(i) > 20000:
				pick = rng.choice(len(i), 20000, replace=False)
				i, j = i[pick], j[pick]
			dist = (S[i] != S[j]).sum(1)
			h2, _ = np.histogram(dist, bins=bins, density=True)
			hs2 = h2 / h2.max() * 0.9 if h2.max() > 0 else h2
			if c.branch == "ref":
				axes[1].fill_between(x, y0, y0 + hs2, step="mid", color=col, alpha=0.35, lw=0)
			axes[1].step(x, y0 + hs2, where="mid", color=col, ls=kw["ls"], lw=1)
	for ax in axes:
		ax.axvline(L * 0.95, color=INK2, ls=":", lw=1)
		ax.set_xlim(0, L)
		ax.grid(axis="y", visible=False)
	axes[0].set_yticks(range(len(Ts)))
	axes[0].set_yticklabels([f"T = {T:g}" for T in Ts])
	axes[0].set_xlabel("Hamming distance to the reference")
	axes[1].set_xlabel("pairwise Hamming distance between equilibrium sequences")
	axes[0].set_title("Every equilibrium move", loc="left", fontsize=9, color=INK)
	axes[1].set_title(f"{n_seq} evenly spaced equilibrium sequences per chain", loc="left", fontsize=9, color=INK)
	from matplotlib.lines import Line2D
	fig.legend([Line2D([], [], color=REF_C, lw=1.5), Line2D([], [], color=RND_C, ls="--", lw=1.5),
		Line2D([], [], color=INK2, ls=":", lw=1)], ["reference start (filled)", "random start",
		"a random sequence, 95% different"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
	fig.tight_layout(rect=(0, 0.04, 1, 1))
	fig.savefig(os.path.join(out, "hd_distributions.png"))
	plt.close(fig)


def fig_alt_convergence(alt, out, window):
	"""Does a chain started 175 substitutions away arrive where the reference-started chain
	already sits? One line per temperature, with that chain's equilibrium level as a dashed
	rule in the same colour. Needs no decode, so it can be looked at while the runs are
	still going."""
	if not alt:
		return
	Ts = [c.Tf for c in alt]
	fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
	for c in alt:
		col = t_color(c.Tf, Ts)
		m = c.d["move"]
		axes[0].plot(m, rolling(c.d["U"], window), color=col, lw=1.4)
		axes[1].plot(m, rolling(c.d["Hd"], window), color=col, lw=1.4)
		tgt = ladder_target(c.T)
		if tgt:
			axes[0].axhline(tgt[0], color=col, ls=":", lw=1.1)
			axes[1].axhline(tgt[1], color=col, ls=":", lw=1.1)
		i = np.searchsorted(m, c.eq_start)
		if c.eq_ok and i < len(m):
			axes[0].plot(m[i], rolling(c.d["U"], window)[max(i, window - 1)], "o", ms=5,
				color=col, mfc="white", mew=1.4)
	axes[0].set_yscale("log")
	axes[0].set_ylabel(f"U  (rolling mean, {window} moves)")
	axes[1].set_ylabel("Hd to the reference")
	axes[1].set_xlabel("move")
	axes[0].set_title("Chains started from the Drosophila homologue, Hd 175 from the reference.\n"
		"Dotted: where the reference-started chain sits at equilibrium. A hollow dot marks the "
		"plateau.", loc="left", fontsize=9, color=INK)
	t_legend(axes[1], Ts, starts=())
	fig.savefig(os.path.join(out, "alt_convergence.png"))
	plt.close(fig)


def fig_chain(c, sc, out, window):
	"""One chain, protein G style (plot_run.py): raw thin, cumulative mean, rolling mean."""
	m = c.d["move"]
	s = sc[sc.label == c.label].sort_values("move") if not sc.empty else sc
	series = [("U", c.d["U"]), ("Hd to the reference", c.d["Hd"].astype(float)),
		("acceptance", c.d["acc"].astype(float))]
	n = len(series) + (len(DECODED) if not s.empty else 0)
	fig, axes = plt.subplots(n, 1, figsize=(8, 1.9 * n), sharex=True)
	for ax, (name, x) in zip(axes, series):
		if name != "acceptance":
			ax.plot(m, x, color=REF_C, lw=0.4, alpha=0.25)
		ax.plot(m, np.cumsum(x) / np.arange(1, len(x) + 1), color=INK2, lw=1, label="cumulative mean")
		ax.plot(m, rolling(x, window if name != "acceptance" else max(window, 2000)), color=REF_C, lw=1.4,
			label="rolling mean")
		ax.set_ylabel(name)
	for ax, (col, name) in zip(axes[len(series):], DECODED):
		ax.plot(s.move, s[col], color=REF_C, lw=1, marker="o", ms=2.5)
		ax.set_ylabel(name)
	for ax in axes:
		ax.axvline(c.eq_start, color=RND_C, lw=1.2)
	axes[0].legend(loc="upper right", fontsize=7)
	how = "t_eq (R-hat)" if c.group == "ladder" else ("plateau test" if c.eq_ok else "plateau test NOT passed")
	axes[0].set_title(f"{c.label}  T = {c.T}, {'reference' if c.branch == 'ref' else 'random'} start.  Orange "
		f"line: equilibrium from move {c.eq_start} ({how})", loc="left", fontsize=9, color=INK)
	axes[-1].set_xlabel("move")
	os.makedirs(os.path.join(out, "chains"), exist_ok=True)
	fig.savefig(os.path.join(out, "chains", f"{c.label}.png"))
	plt.close(fig)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--scores", nargs="*", default=[os.path.join(MONTE_CARLO_DIR, "energy_rmsd", "scores.csv"),
		os.path.join(MONTE_CARLO_DIR, STUDY, "hot", "scores.csv")])
	ap.add_argument("--controls", default=os.path.join(MONTE_CARLO_DIR, "energy_rmsd", "controls_scores.csv"))
	ap.add_argument("--out-dir", default=os.path.join(MONTE_CARLO_DIR, STUDY, "hot", "plots"))
	ap.add_argument("--no-ladder", action="store_true", help="sweep chains only")
	ap.add_argument("--window", type=int, default=500, help="rolling mean, in moves")
	ap.add_argument("--n-seq", type=int, default=200, help="equilibrium sequences per chain for pairwise Hamming")
	ap.add_argument("--min-eq", type=int, default=1000)
	ap.add_argument("--k-tau", type=float, default=20.0)
	ap.add_argument("--no-chain-figs", action="store_true")
	ap.add_argument("--no-alt", action="store_true", help="skip the homologue-started chains")
	ap.add_argument("--seed", type=int, default=0)
	a = ap.parse_args()
	os.makedirs(a.out_dir, exist_ok=True)

	alt = [] if a.no_alt else alt_chains(a.min_eq, a.k_tau)
	chains = ([] if a.no_ladder else ladder_chains()) + sweep_chains(a.min_eq, a.k_tau) + alt
	print(f"{len(chains)} chains: " + ", ".join(c.label + ("" if c.eq_ok else "(not eq.)") for c in chains))
	sc = read_scores(a.scores, chains)
	# Single quotes inside: nesting the same quote in an f-string needs Python 3.12,
	# and astaroth's env is 3.11.
	print(f"{len(sc)} decoded frames matched to them, {int(sc['at_eq'].sum()) if len(sc) else 0} at equilibrium")
	base, rand = {}, {}
	if os.path.isfile(a.controls):
		ctl = pd.read_csv(a.controls)
		r = ctl[ctl.label == "reference"]
		base = {c: float(r[c].iloc[0]) for c, _ in DECODED if c in r and len(r)}
		rr = ctl[ctl.label == "rand"]
		rand = {c: float(rr[c].median()) for c, _ in DECODED if c in rr and len(rr) and rr[c].notna().any()}

	fig_alt_convergence(alt, a.out_dir, a.window)
	fig_sweep_traces(chains, a.out_dir, a.window)
	fig_decoded_vs_time(chains, sc, a.out_dir, base, rand)
	fig_vs_T(chains, sc, a.out_dir, base, rand)
	fig_hd_distributions(chains, a.out_dir, a.n_seq, a.seed)
	if not a.no_chain_figs:
		for c in chains:
			fig_chain(c, sc, a.out_dir, a.window)
	print(f"Figures -> {a.out_dir}")


if __name__ == "__main__":
	main()
