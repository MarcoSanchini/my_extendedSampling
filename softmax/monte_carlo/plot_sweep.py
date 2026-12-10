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


def solo_temps(chains):
	"""Temperatures carrying a single chain.

	One chain can only be judged by its own plateau test (MSER + Geweke + length), and that
	test passes on a frozen chain that has gone nowhere. R-hat across two overdispersed starts
	is the test that can fail for the right reason, and it needs a second chain. So these
	temperatures are kept out of the main figures and re-drawn on their own under
	single_chain/, and every temperature left in the main figures has at least two chains with
	its R-hat written in equilibrium_status.csv and in the README.
	"""
	by = {}
	for c in chains:
		by.setdefault(f"{c.Tf:g}", []).append(c)
	return {T for T, cs in by.items() if len(cs) < 2}


def write_status(chains, out, min_eq, k_tau):
	"""One row per temperature: which starts ran there, R-hat per pair, and the verdict that
	decides whether the temperature appears in the main figures. Written next to the figures so
	a number read off a plot can always be traced back to the test behind it."""
	import hot_sweep
	found = hot_sweep.chain_segments(min_eq, k_tau)
	solo = solo_temps(chains)
	rows = []
	for T in sorted({f"{c.Tf:g}" for c in chains}, key=float):
		by = {k: [seg for _, _, seg in v] for k, v in found.get(T, {}).items()}
		taus = {k: [q["tau_U"] for _, q, _ in v] for k, v in found.get(T, {}).items()}
		# the difference of the two means over its own standard error (each s.e. already
		# inflated by sqrt(tau_U/n)). With N_eff of 2-28 on this ladder this is the
		# statement that is resolved; R-hat's third digit is not. See doc section 2.7.
		best = {k: max(v, key=lambda t: len(t[2]))[1] for k, v in found.get(T, {}).items()}
		z_U = np.nan
		if "ref" in best and "hom" in best:
			se = (best["ref"]["U_se"] ** 2 + best["hom"]["U_se"] ** 2) ** 0.5
			z_U = (best["ref"]["U"] - best["hom"]["U"]) / se if se else np.nan
		refs, homs, rnds = by.get("ref", []), by.get("hom", []), by.get("rnd", [])
		# a comparison needs BOTH kinds: rhat_of(refs + []) is the ref column, not a cross test
		cross = lambda a, b: hot_sweep.rhat_of(a + b) if a and b else (np.nan, 0)
		r_hom, n_hom = cross(refs, homs)                   # every chain, as Gelman-Rubin asks
		r_ref, _ = hot_sweep.rhat_of(refs)
		r_rnd, _ = cross(refs, rnds)
		# and the same comparison on the longest chain of each kind: fewer chains, longer
		# window. Where the two disagree across the cut, R-hat is not resolved there.
		L, H = hot_sweep.longest_first(refs), hot_sweep.longest_first(homs)
		r_pair, n_pair = cross(L[:1], H[:1])
		tau_max = max(taus.get("ref", [np.nan]) + taus.get("hom", [np.nan]))
		neff = n_hom / tau_max if n_hom and np.isfinite(tau_max) and tau_max > 0 else np.nan
		both = [r for r in (r_hom, r_pair) if np.isfinite(r)]
		rows.append({"T": float(T), "n_chains": sum(len(v) for v in by.values()) or
			sum(1 for c in chains if f"{c.Tf:g}" == T),
			"starts": "+".join(k for k in ("ref", "hom", "rnd") if by.get(k)),
			"rhat_ref_hom": r_hom, "n_moves": n_hom, "rhat_ref_hom_pair": r_pair,
			"n_moves_pair": n_pair, "n_eff": neff, "z_U": z_U,
			"rhat_ref_ref": r_ref, "rhat_ref_rnd": r_rnd,
			"in_main_figures": T not in solo,
			"verdict": "single chain, plateau test only" if T in solo else
				("two starts, no homologue chain" if not both else
				("<U> differs by %.1f s.e." % z_U if np.isfinite(z_U) and abs(z_U) >= 2 else
				("R-hat(ref,hom) NOT YET" if min(both) >= 1.05 else
				("PASS (R-hat straddles the cut, <U> agrees)" if max(both) >= 1.05 else "PASS"))))})
	df = pd.DataFrame(rows)
	df.to_csv(os.path.join(out, "equilibrium_status.csv"), index=False)
	return df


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
	# Reference-started chains only. The random-started ones are left out of this figure and
	# of sweep_decoded_vs_time on purpose: below T = 64 they are frozen glass (acceptance
	# 0.004-0.03, tens of accepted moves in a whole window) and above it they sit on their own
	# branch, which never meets the reference branch until T = 1000. Overlaying them doubled
	# the number of lines without a comparison being possible, and nothing could be read off
	# either panel. The two branches are still contrasted in vs_T.png, in hd_distributions.png
	# and in each chain's own figure under chains/.
	sw = [c for c in chains if c.group == "sweep" and c.branch != "rnd"]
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
	axes[0].set_title("The hot sweep, reference-started chains. A dot marks where the plateau test says "
		"equilibrium begins.", loc="left", fontsize=9, color=INK)
	t_legend(axes[1], Ts, starts=("ref",))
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
	sw = {c.label: c for c in chains if c.group == "sweep" and c.branch != "rnd"}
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
	axes[0].set_title("Decoded structure against time, reference-started chains. Dashed grey: the reference's "
		"own decode; dotted grey: a uniform random sequence.", loc="left", fontsize=9, color=INK)
	axes[-1].set_xlabel("move")
	t_legend(axes[1], Ts, starts=("ref",))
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


def fig_vs_T(chains, sc, out, base, rand, only_ref=False, name="vs_T.png"):
	st = per_chain_stats(chains)
	if st.empty:
		return
	lab2 = {c.label: c for c in chains}
	# Frames are matched to EVERY chain on disk, while this figure may have been handed a
	# subset (the single-chain temperatures are drawn separately), so drop the frames whose
	# chain is not in it -- otherwise lab2[l] raises a KeyError on the excluded labels.
	dec = sc[sc["at_eq"] & sc.label.isin(lab2)] if not sc.empty else sc
	panels = [("U", "<U>", True), ("Hd", "<Hd> to the reference", False), ("C", "Var(U) / T^2", True),
		("acc", "acceptance", False)] + [(c, n, False) for c, n in DECODED]
	fig, axes = plt.subplots(2, 4, figsize=(15, 7))
	# NOT `name`: the argument of that name is this figure's FILENAME, and rebinding it in
	# the loop wrote both versions of this figure to the last panel's y-label --
	# "Rg over the CA atoms (A).png" -- and no vs_T.png at all.
	for ax, (col, ylab, logy) in zip(axes.flat, panels):
		for br in (("ref",) if only_ref else ("ref", "rnd")):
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
		ax.set_title(ylab, loc="left", fontsize=9, color=INK)
		ax.set_xlabel("T")
	from matplotlib.lines import Line2D
	h = [Line2D([], [], color=REF_C, marker="o", ls="-", ms=5), Line2D([], [], color=RND_C, marker="s",
		mfc="white", ls="--", ms=5), Line2D([], [], color=INK2, marker="x", ls="none", ms=6),
		Line2D([], [], color=INK2, ls="--", lw=1), Line2D([], [], color=INK2, ls=":", lw=1)]
	labels = ["reference start", "random start", "chain not equilibrated (single-chain test)",
		"the reference's own decode", "uniform random sequence"]
	if only_ref:
		h, labels = h[:1] + h[2:], labels[:1] + labels[2:]
	fig.legend(h, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.03))
	fig.suptitle("The ladder from T = 1 to the hot sweep"
		+ (", REFERENCE-STARTED CHAINS ONLY. " if only_ref else ". ")
		+ "Left of the grey band (T = 16): equilibrium by R-hat between two chains; right of it: by "
		"each chain's own plateau test. Decoded panels: median and interquartile range of the "
		"equilibrium frames.", x=0.01, ha="left", fontsize=9, color=INK)
	fig.tight_layout(rect=(0, 0.03, 1, 0.95))
	fig.savefig(os.path.join(out, name))
	plt.close(fig)
	if only_ref:
		return
	st.sort_values(["T", "branch", "label"]).to_csv(os.path.join(out, "vs_T_chains.csv"), index=False)
	if not dec.empty:
		g = dec.assign(Tf=[lab2[l].Tf for l in dec.label], branch=[lab2[l].branch for l in dec.label])
		agg = g.groupby(["Tf", "branch"])[[c for c, _ in DECODED]].median().reset_index()
		agg.to_csv(os.path.join(out, "vs_T_decoded_medians.csv"), index=False)


def eq_sequences(c, n_seq):
	"""n_seq equilibrium sequences of this chain, evenly spread over its window and replayed
	from data.dat. Evenly spread rather than random so the sample covers the whole window."""
	from energy_vs_rmsd import replay
	from analyze_nsites import read_start
	e = c.eq()
	moves = c.d["move"][e]
	want = np.unique(np.linspace(moves[0], moves[-1], n_seq).round().astype(int))
	seqs, _ = replay(c.d, read_start(c.run), [int(m) for m in want])
	return np.array([np.frombuffer(x.encode(), np.uint8) for x in seqs.values()])


def pairwise_hd(S, rng, cap=20000):
	"""All pairwise Hamming distances among these sequences, subsampled to cap pairs."""
	i, j = np.triu_indices(len(S), 1)
	if len(i) > cap:
		pick = rng.choice(len(i), cap, replace=False)
		i, j = i[pick], j[pick]
	return (S[i] != S[j]).sum(1)


def verdict_chain(chains_here, branch):
	"""The chain of that start kind a figure should show when it is allowed only one: the one
	with the LONGEST equilibrium window, which is exactly the chain `write_status` feeds to
	the z test and to the `pair` R-hat (`max(..., key=len)` there, `longest_first` in
	hot_sweep). Ties go to chain 0. Picking it by name instead would silently disagree with
	the verdict printed beside the figure the day a second chain is the longer one."""
	here = [c for c in chains_here if c.branch == branch and c.eq().sum() >= 10]
	if not here:
		return None
	return sorted(here, key=lambda c: (-int(c.eq().sum()), ".c" in c.label, c.label))[0]


def row_verdict(T, chains_here, status):
	"""(ok, note) for one temperature: is its equilibrium DEMONSTRATED, and if not, why not.

	A single chain's plateau test is necessary but not sufficient -- a frozen chain passes it.
	The sufficient condition is agreement between two chains started far apart, so a
	temperature is black here only when every chain drawn there passed its own plateau test
	AND some cross-start comparison at that temperature passes R-hat < 1.05. Above T = 48 the
	only second start is the uniform random one, and it sits on its own branch (R-hat 33-62),
	so those rows are red: the reference branch there is metastable and its distribution is an
	upper bound on foldedness, not a demonstrated equilibrium. That is the same rule the atlas
	figures use, so the eight black temperatures are the same eight in both documents.
	"""
	bad = [c.label for c in chains_here if not c.eq_ok]
	r = None
	if status is not None and len(status):
		rows = status[np.isclose(status["T"], T)]
		r = rows.iloc[0] if len(rows) else None
	hom = rnd = pair = z_U = float("nan")
	if r is not None:
		hom, rnd = r.get("rhat_ref_hom", np.nan), r.get("rhat_ref_rnd", np.nan)
		pair, z_U = r.get("rhat_ref_hom_pair", np.nan), r.get("z_U", np.nan)
	# R-hat FIRST, and it overrides the per-chain plateau verdict where it passes. Geweke is a
	# one-chain heuristic and flags residual drift on a chain that is in fact already mixing
	# with its partner; agreement between two chains started far apart is the stronger
	# statement, so a passing R-hat is not vetoed by a failing Geweke.
	# Demonstrated means the two starts agree WHERE THE CHAINS CAN RESOLVE IT: |z| < 2 on
	# the difference of the two <U>, with its tau-corrected standard error, AND an R-hat
	# under 1.05 on at least one of the two ways of forming the comparison. N_eff is 2-28
	# here, so R-hat's third digit is noise (doc 2.7) and z is the sharper test; a
	# temperature where the two R-hat readings straddle the cut but <U> agrees is still
	# black, and one where <U> differs by 2 s.e. or more is red whatever R-hat says.
	both = [x for x in (hom, pair) if np.isfinite(x)]
	if np.isfinite(z_U) and abs(z_U) >= 2:
		return False, f"<U> differs by {abs(z_U):.1f} s.e."
	if both and min(both) < 1.05:
		return True, ""
	if np.isfinite(rnd) and rnd < 1.05:
		return True, ""
	if both:
		return False, f"R-hat(ref,hom) {min(both):.2f}"
	if np.isfinite(rnd):
		return False, "the two branches are apart"
	if bad:
		return False, "plateau test not passed"
	starts = str(r.get("starts", "")) if r is not None else ""
	n = int(r.get("n_chains", 0)) if r is not None else len(chains_here)
	if n >= 2 and "hom" not in starts and "rnd" not in starts:
		return False, "reference seeds only"
	return False, "one chain only"


def fig_hd_distributions(chains, out, n_seq, seed, status=None, only_ref=False,
		name="hd_distributions.png", one_per_branch=False):
	"""One row per temperature. Left: Hd to the reference over every equilibrium move. Right:
	pairwise Hamming distance between n_seq equilibrium sequences evenly spread over the window,
	replayed from data.dat (the protein G p(q) plot, as a distance).

	A temperature whose label is RED is one where equilibrium is not demonstrated; `row_verdict`
	says what the rule is and the label carries the reason. With only_ref, EVERY second start
	is left out -- the random one and the homologue one -- so what remains is the reference
	branch alone; that is the figure to read when the question is what the sampler's ensemble
	looks like rather than whether two starts meet. (Before 8 December only_ref dropped the
	random chains, and the homologue chains stayed on in the same orange, which is what the
	surviving orange lines in hd_distributions_reference.png were.)
	"""
	use = [c for c in chains if c.eq().sum() >= 10 and not (only_ref and c.branch != "ref")]
	if one_per_branch:
		# One chain per start kind per temperature, the one `verdict_chain` picks, so that what
		# is drawn is the chain the verdict in the row label was computed on. Both reference
		# chains were drawn until 10 December, and at T = 1, 1.5 and 2 the second one is less
		# than half the length of the first and was never extended, so the figure showed a
		# distribution that no printed number refers to.
		keep = {id(c) for T in {x.Tf for x in use} for b in ("ref", "hom", "rnd")
			for c in [verdict_chain([x for x in use if x.Tf == T], b)] if c is not None}
		use = [c for c in use if id(c) in keep]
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
			# one colour per start kind, as everywhere else: a homologue chain is GREEN,
			# not the random chain's orange (they were both orange here until 8 December)
			col = t_color(T, Ts) if c.branch == "ref" else kw["color"]
			h, _ = np.histogram(c.d["Hd"][e], bins=bins, density=True)
			hs = h / h.max() * 0.9 if h.max() > 0 else h
			x = np.arange(0, L + 1)
			if c.branch == "ref":
				axes[0].fill_between(x, y0, y0 + hs, step="mid", color=col, alpha=0.35, lw=0)
			axes[0].step(x, y0 + hs, where="mid", color=col, ls=kw["ls"], lw=1)
			# pairwise distances among evenly spaced equilibrium states
			dist = pairwise_hd(eq_sequences(c, n_seq), rng)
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
	labs, cols = [], []
	for T in Ts:
		ok, why = row_verdict(T, [c for c in use if c.Tf == T], status)
		labs.append(f"T = {T:g}" + ("" if ok else f"\n{why}"))
		cols.append(INK if ok else RND_C)
	axes[0].set_yticklabels(labs)
	for t, c in zip(axes[0].get_yticklabels(), cols):
		t.set_color(c)
		t.set_fontsize(8 if "\n" in t.get_text() else 9)
	axes[0].set_xlabel("Hamming distance to the reference")
	axes[1].set_xlabel("pairwise Hamming distance between equilibrium sequences")
	axes[0].set_title("Every equilibrium move", loc="left", fontsize=9, color=INK)
	axes[1].set_title(f"{n_seq} evenly spaced equilibrium sequences per chain", loc="left", fontsize=9, color=INK)
	from matplotlib.lines import Line2D
	h = [Line2D([], [], color=REF_C, lw=1.5)]
	labels = ["reference start (filled)"]
	if not only_ref:
		h += [Line2D([], [], color=RND_C, ls="--", lw=1.5),
			Line2D([], [], color=HOM_C, ls="-.", lw=1.5)]
		labels += ["random start", "homologue start"]
	h += [Line2D([], [], color=INK2, ls=":", lw=1), Line2D([], [], color=RND_C, lw=0, marker="$T$", ms=8)]
	labels += ["a random sequence, 95% different",
		"red label: equilibrium not demonstrated (see docs/pten_equilibrium.md 2.5 and 2.7)"]
	if one_per_branch:
		h.append(Line2D([], [], color=INK2, lw=0))
		labels.append("one chain per temperature: the one the verdict was computed on, "
			"i.e. the longest equilibrium window")
	fig.legend(h, labels, loc="lower center", ncol=2 if only_ref else 4, bbox_to_anchor=(0.5, -0.03))
	fig.tight_layout(rect=(0, 0.05, 1, 1))
	fig.savefig(os.path.join(out, name))
	plt.close(fig)


def fig_hamming_per_T(chains, out, n_seq, seed, status=None, sub_dir="hamming"):
	"""One figure per temperature, written to <out>/hamming/T<T>.png, from the
	REFERENCE-STARTED chain's equilibrium window only.

	Two panels, the same two quantities as the ridge figure but drawn properly rather than as
	a normalised ridge, so a single temperature can be read off exactly:
	  left   Hamming distance to the human reference, over every equilibrium move;
	  right  pairwise Hamming distance between n_seq equilibrium sequences, which is the width
	         of the ensemble itself rather than its distance from one point.
	The title is red when equilibrium at that temperature is not demonstrated (`row_verdict`),
	so a figure cannot be quoted without its status travelling with it.

	It also states the window as a RANGE OF MOVES and the sampling as a SPACING IN UNITS OF
	tau_U. Both were ambiguous before: the old title said "180001 equilibrium moves", which
	is a 180000-move window counted inclusively at both ends (hence the trailing 1), and
	"200 sequences", which reads as 200 independent ones. They are not independent -- they
	are evenly spaced over the window, and the spacing is a fraction of tau_U at every
	temperature, so the honest count of independent samples is window / tau_U, which this
	title now gives as N_eff.
	"""
	d = os.path.join(out, sub_dir)
	os.makedirs(d, exist_ok=True)
	rng = np.random.default_rng(seed)
	bins = np.arange(0, L + 2) - 0.5
	for T in sorted({c.Tf for c in chains}):
		c = verdict_chain([x for x in chains if x.Tf == T], "ref")
		if c is None:
			continue
		hd = c.d["Hd"][c.eq()]
		dist = pairwise_hd(eq_sequences(c, n_seq), rng)
		from energy_vs_rmsd import tau_int
		moves = c.d["move"][c.eq()]
		span = int(moves[-1] - moves[0])
		tau = tau_int(c.d["U"][c.eq()])
		tau = float(tau[0]) if isinstance(tau, tuple) else float(tau)
		gap = span / max(n_seq - 1, 1)
		sampling = (f"{n_seq} sequences, one every {gap:,.0f} moves"
			+ (f" = {gap / tau:.2f} tau_U" if np.isfinite(tau) and tau > 0 else "")
			+ (f"; tau_U {tau:,.0f}, so the window holds about {span / tau:.0f} independent "
				"samples" if np.isfinite(tau) and tau > 0 else ""))
		ok, why = row_verdict(T, [x for x in chains if x.Tf == T], status)
		fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
		for ax, x, name, med in ((axes[0], hd, "Hamming distance to the reference", np.median(hd)),
				(axes[1], dist, "pairwise Hamming distance within the ensemble", np.median(dist))):
			ax.hist(x, bins=bins, density=True, color=REF_C, alpha=0.75, lw=0)
			ax.axvline(med, color=INK, lw=1.2)
			ax.axvline(L * 0.95, color=INK2, ls=":", lw=1)
			ax.set_xlim(0, L)
			ax.set_xlabel(name)
			ax.set_ylabel("density")
			ax.set_title(f"median {med:.0f} of {L}", loc="left", fontsize=8.5, color=INK2)
		fig.suptitle(f"T = {T:g}, reference start ({c.label}), moves {moves[0]:,} to "
			f"{moves[-1]:,} past the plateau ({span:,})\n{sampling}"
			+ ("" if ok else f"\nEQUILIBRIUM NOT DEMONSTRATED: {why}"),
			x=0.01, ha="left", fontsize=9.5, color=INK if ok else RND_C)
		fig.tight_layout(rect=(0, 0, 1, 0.93 if ok else 0.87))
		fig.savefig(os.path.join(d, f"T{T:g}.png"))
		plt.close(fig)
		print(f"  hamming/T{T:g}.png  Hd {np.median(hd):.0f}, pairwise {np.median(dist):.0f}"
			+ ("" if ok else f"  [{why}]"))


def fig_basin_test(chains, out, n_seq, seed, status=None):
	"""Do the two chains that AGREE IN ENERGY also occupy the same region of sequence space?

	R-hat is computed on U, a scalar projection of a 324-dimensional state, so two chains can
	agree in the distribution of U while sitting in different basins of equal energy: passing
	is necessary, not sufficient. This is the direct test, and it needs no new sampling.

	For each temperature that has both a reference-started and a homologue-started chain, take
	n_seq equilibrium sequences from each and compare the WITHIN-chain pairwise Hamming
	distances with the CROSS-chain ones. If both chains sample the same distribution, a pair
	drawn one from each chain is statistically the same as a pair drawn from one chain, so the
	two histograms coincide. If they sit in separate basins, the cross distances are
	systematically larger while U says nothing is wrong.

	The number reported is the gap between the cross median and the pooled within median, in
	units of the within distribution's standard deviation -- a small, dimensionless excess.
	"""
	os.makedirs(out, exist_ok=True)
	rows, panels = [], []
	for T in sorted({c.Tf for c in chains}):
		here = [c for c in chains if c.Tf == T and c.eq().sum() >= 10]
		ref = [c for c in here if c.branch == "ref"]
		hom = [c for c in here if c.branch == "hom"]
		if not ref or not hom:
			continue
		rnd = [c for c in here if c.branch == "rnd"]
		panels.append((T, sorted(ref, key=lambda x: (".c" in x.label, x.label))[0], hom[0],
			rnd[0] if rnd else None))
	if not panels:
		print("[skip] basin_test: no temperature has both a reference and a homologue chain")
		return
	rng = np.random.default_rng(seed)
	bins = np.arange(0, L + 2) - 0.5
	fig, axes = plt.subplots(len(panels), 1, figsize=(9, 1.9 * len(panels)), squeeze=False, sharex=True)
	for i, (T, cr, ch, cd) in enumerate(panels):
		A, B = eq_sequences(cr, n_seq), eq_sequences(ch, n_seq)
		win = np.concatenate([pairwise_hd(A, rng), pairwise_hd(B, rng)])
		cross = (A[:, None, :] != B[None, :, :]).sum(2).ravel()
		sd = win.std() or 1.0
		excess = (np.median(cross) - np.median(win)) / sd
		# POSITIVE CONTROL. A test that cannot fail proves nothing, so where a random-started
		# chain exists at the same temperature -- a chain we know from R-hat 33-150 is on a
		# different branch -- the same statistic is computed against it. That number is what
		# "apart" looks like on this scale.
		ctl = float("nan")
		if cd is not None:
			C = eq_sequences(cd, n_seq)
			ctl = (np.median((A[:, None, :] != C[None, :, :]).sum(2)) - np.median(win)) / sd
		ok, why = row_verdict(T, [c for c in chains if c.Tf == T], status)
		ax = axes[i][0]
		ax.hist(win, bins=bins, density=True, color=REF_C, alpha=0.6, lw=0, label="within a chain")
		ax.hist(cross, bins=bins, density=True, color=HOM_C, alpha=0.55, lw=0,
			label="between the two chains")
		if cd is not None:
			ax.hist((A[:, None, :] != C[None, :, :]).sum(2).ravel(), bins=bins, density=True,
				histtype="step", color=RND_C, ls="--", lw=1.1,
				label="control: against the random-started chain")
		ax.axvline(np.median(win), color=REF_C, lw=1.2)
		ax.axvline(np.median(cross), color=HOM_C, lw=1.2)
		ax.set_ylabel(f"T = {T:g}", fontsize=9)
		same = abs(excess) < 0.5
		ax.set_title(f"within {np.median(win):.0f}, between {np.median(cross):.0f}, "
			f"excess {excess:+.2f} sd" + ("   same region" if same else "   APART")
			+ ("" if not np.isfinite(ctl) else f"      (control vs the random start: {ctl:+.2f} sd)"),
			loc="left", fontsize=8.5, color=INK if same else RND_C)
		if i == 0:
			ax.legend(loc="upper left", fontsize=8)
		rows.append({"T": T, "ref": cr.label, "hom": ch.label, "n_seq": min(len(A), len(B)),
			"within_median": float(np.median(win)), "cross_median": float(np.median(cross)),
			"within_sd": float(sd), "excess_sd": float(excess),
			"control_excess_sd_vs_random": float(ctl), "rhat_verdict": "ok" if ok else why})
	axes[-1][0].set_xlabel("Hamming distance between two equilibrium sequences")
	axes[-1][0].set_xlim(0, L)
	fig.suptitle("Do the chains that agree in ENERGY also occupy the same region of SEQUENCE "
		"space?\nBlue: pairs from one chain. Aqua: pairs taken one from each. They coincide if "
		"the two starts found the same ensemble.", x=0.01, ha="left", fontsize=9.5, color=INK)
	fig.tight_layout(rect=(0, 0, 1, 0.97))
	fig.savefig(os.path.join(out, "basin_test.png"))
	plt.close(fig)
	df = pd.DataFrame(rows)
	df.to_csv(os.path.join(out, "basin_test.csv"), index=False)
	print(df.to_string(index=False))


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


def start_hd(run):
	"""The Hamming distance of this chain's starting sequence, from its own start.txt
	("# Hd_to_ref: 175"). Worth printing per row now that the cold temperatures use a nearer
	second start than the warm ones."""
	try:
		with open(os.path.join(run, "start.txt")) as f:
			for line in f:
				if "Hd_to_ref" in line:
					return int(float(line.split(":")[1]))
	except (OSError, ValueError, IndexError):
		pass
	return None


def fig_convergence_pairs(out, window, min_eq, k_tau, t_min=0.0):
	"""One row per temperature, two panels: U and Hd against move, with every chain that
	exists there superposed -- the reference-started chains and the homologue-started one.

	This is the equilibrium evidence in one picture. The two starts approach from opposite
	sides: the reference begins at U = 0 and Hd = 0 and climbs, the homologue begins far
	above in U at Hd 175 and falls. Where the two traces end up on top of each other, the
	distribution does not depend on where the chain started, which is what equilibrium
	means. R-hat over the post-plateau windows is printed on each row; a shaded span marks
	each chain's own plateau.

	Every temperature with a homologue-started chain is drawn. The cold rows use a CLOSER
	second start (Electrophorus at Hd 63 for T = 1, Mytilus at Hd 117 for T = 1.5) than
	the Drosophila sequence at Hd 175 used
	from T = 2 up, because at acceptance 0.010-0.027 a chain 175 substitutions away cannot
	arrive in affordable time, while those ensembles only reach Hd 28 and 59 themselves. Each
	row's legend says which start it used. --pairs-t-min still excludes cold rows if wanted.
	"""
	import hot_sweep
	found = hot_sweep.chain_segments(min_eq, k_tau)
	rows = sorted((T for T, by in found.items() if "hom" in by and float(T) > t_min), key=float)
	if not rows:
		return
	fig, axes = plt.subplots(len(rows), 2, figsize=(11, 2.1 * len(rows)), squeeze=False)
	for r, T in enumerate(rows):
		by = found[T]
		pair = [hot_sweep.longest_first([seg for _, _, seg in by[k]])[0] for k in ("ref", "hom")] \
			if "ref" in by and "hom" in by else []
		rh, n = hot_sweep.rhat_of(pair)
		for kind in ("ref", "hom"):
			for i, (run, p, _) in enumerate(by.get(kind, [])):
				d = Chain(f"T{T}.{kind}", T, kind, "pair", run, p["plateau_at"], p["ok"]).d
				st, m = STYLE[kind], d["move"]
				for col, (key, _lab) in enumerate((("U", ""), ("Hd", ""))):
					ax = axes[r][col]
					ax.plot(m, rolling(d[key], window), color=st["color"], ls=st["ls"], lw=1.3,
						alpha=1.0 if i == 0 else 0.45,
						label=st["label"] if (col == 0 and i == 0) else None)
					if i == 0:
						ax.axvspan(p["plateau_at"], m[-1], color=st["color"], alpha=0.05, lw=0)
		axes[r][0].set_yscale("log")
		axes[r][0].set_ylabel(f"T = {T}\nU", fontsize=9)
		axes[r][1].set_ylabel("Hd to reference", fontsize=8)
		verdict = "-" if not np.isfinite(rh) else f"{rh:.3f}"
		ok = np.isfinite(rh) and rh < 1.05
		hd0 = start_hd(by["hom"][0][0]) if by.get("hom") else None
		axes[r][1].set_title("" if hd0 is None else f"homologue start at Hd {hd0}", loc="right",
			fontsize=8, color=HOM_C)
		axes[r][0].set_title(f"R-hat(ref, hom) = {verdict}" + (f" on {n} moves" if n else "")
			+ ("   PASS" if ok else ("   not yet" if np.isfinite(rh) else "")),
			loc="left", fontsize=8, color=INK if ok else RND_C)
		if r == 0:
			axes[r][0].legend(loc="upper right", fontsize=8)
		for col in (0, 1):
			if r < len(rows) - 1:
				axes[r][col].set_xlabel("")
			else:
				axes[r][col].set_xlabel("move")
	fig.suptitle("Convergence from two starts. Blue: from the human reference, climbing. "
		"Aqua: from the Drosophila\nhomologue 175 substitutions away, falling. Shaded: each "
		"chain's own plateau. Faint: further reference seeds.",
		x=0.01, ha="left", fontsize=9.5, color=INK)
	fig.tight_layout(rect=(0, 0, 1, 0.985))
	fig.savefig(os.path.join(out, "convergence_pairs.png"))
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
	ap.add_argument("--pairs-t-min", type=float, default=0.0,
		help="convergence_pairs.png covers temperatures above this")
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

	status = write_status(chains, a.out_dir, a.min_eq, a.k_tau)
	solo = solo_temps(chains)
	shown = [c for c in chains if f"{c.Tf:g}" not in solo]
	only_one = [c for c in chains if f"{c.Tf:g}" in solo]
	if only_one:
		print("single chain, so out of the main figures and into single_chain/: "
			+ ", ".join(c.label for c in only_one))
	passed = [f"{r.T:g}" for r in status.itertuples() if str(r.verdict).startswith("PASS")]
	print("equilibrium demonstrated (|z| < 2 and R-hat < 1.05) at T = "
		+ (", ".join(passed) if passed else "nowhere"))
	for r in status.itertuples():
		if not str(r.verdict).startswith("PASS") and "single chain" not in str(r.verdict):
			print(f"  T={r.T:g}: {r.verdict}")

	fig_alt_convergence(alt, a.out_dir, a.window)
	fig_convergence_pairs(a.out_dir, a.window, a.min_eq, a.k_tau, a.pairs_t_min)
	fig_sweep_traces(shown, a.out_dir, a.window)
	fig_decoded_vs_time(shown, sc, a.out_dir, base, rand)
	fig_vs_T(shown, sc, a.out_dir, base, rand)
	fig_vs_T(shown, sc, a.out_dir, base, rand, only_ref=True, name="vs_T_reference.png")
	fig_hd_distributions(shown, a.out_dir, a.n_seq, a.seed, status)
	fig_hd_distributions(shown, a.out_dir, a.n_seq, a.seed, status, one_per_branch=True, only_ref=True,
		name="hd_distributions_reference.png")
	fig_hamming_per_T(shown, a.out_dir, a.n_seq, a.seed, status)
	fig_basin_test(shown, a.out_dir, a.n_seq, a.seed, status)
	if only_one:
		solo_dir = os.path.join(a.out_dir, "single_chain")
		os.makedirs(solo_dir, exist_ok=True)
		with open(os.path.join(solo_dir, "README.md"), "w") as f:
			f.write("# Temperatures with a single chain\n\n"
				"These ran one chain only, so there is no second start to compute R-hat against and\n"
				"the only evidence of equilibrium is the chain's own plateau test -- which a frozen\n"
				"chain also passes. They are therefore kept out of the figures in the folder above, so\n"
				"that every temperature in those is one where R-hat across two starts was computed.\n\n"
				+ "".join(f"- `{c.label}`  T = {c.T}, {c.group}, "
					f"{'plateau test passed' if c.eq_ok else 'plateau test NOT passed: ' + c.note}\n"
					for c in only_one)
				+ "\nTo bring one into the main set, run a homologue-started partner at that "
				"temperature\n(`hot_sweep.py`/`run_nsites.py --start "
				"pten1d5r_study/alt_start/start_homolog.txt`) and re-plot.\n")
		fig_hd_distributions(only_one, solo_dir, a.n_seq, a.seed, status)
		if not a.no_chain_figs:
			for c in only_one:
				fig_chain(c, sc, solo_dir, a.window)
	if not a.no_chain_figs:
		for c in shown:
			fig_chain(c, sc, a.out_dir, a.window)
	print(f"Figures -> {a.out_dir}")


if __name__ == "__main__":
	main()
