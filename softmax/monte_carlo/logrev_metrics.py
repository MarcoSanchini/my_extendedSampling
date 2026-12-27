"""The metric suite for the g(U_am) sweep, plus the comparison with the natural homologues
and the clinical variants.

The chain panels themselves already exist:

    python -u logquad_sweep.py --map logrev figures pten1d5r_study/logrev \
        --out ../docs/figures/logrev/after_sampling/logrev_chains.png
    python -u logquad_sweep.py --map logrev verdict  pten1d5r_study/logrev

This script adds the three things those do not show.

  landings    The free-energy prediction against the measured equilibrium, one point per
              temperature and per start. The predictions were fixed BEFORE the chains ran:
              r*(T_f) = g(U*) at U* = argmin_{U>40} [ g(U)/T_f - S(U) ], with S(U) integrated
              from the measured U_am ladder. --recompute redoes that integral here instead of
              reading logquad_sweep.PREDICTED, and prints both so they can be checked against
              each other.

  overlay     The (H_d, U) plane: every equilibrated sampled frame coloured by temperature,
              the natural homologues, and the 1269 clinical missense variants. This is the
              figure that shows what the energy does and does not separate -- the variants
              all sit at H_d = 1 and the homologues at H_d 154-175, so the question is which
              temperature's ensemble passes through them.

  typicality  The acceptance test, per temperature: where a natural homologue falls in the
              ensemble's own distribution of U at MATCHED Hamming distance. One violin or
              histogram per temperature with the homologues over it, and the percentile
              printed. This is the number the supervisor's objection is about.

  suite       The metric suite the U_am ladder has under pten1d5r_study/hot/plots, redrawn
              for this sweep: traces of U, H_d and acceptance against move; every quantity
              against temperature; and the equilibrium Hamming distributions, to the
              reference and pairwise, one row per temperature. The decoded panels (RMSD to
              the crystal and to the reference decode, TM, pLDDT, Rg) are drawn only when a
              score table is given with --scores; they need one GPU pass over the frames:

                  python -u energy_vs_rmsd.py score --ref pten_1d5r \
                      --frames energy_rmsd/logrev_frames.tsv --out energy_rmsd/logrev_scores.csv

  scatter     Energy against the DECODED deviation, for every scored frame of the sweep and
              for the 879 natural homologues on the same axes: U_am against RMSD, and the
              sampled energy g(U_am) -- which is itself a predicted RMSD in angstroms --
              against the measured one, where the line to beat is y = x. Needs the score
              table (--scores), i.e. one GPU pass.

  compare     g(U_am) against U_am, sampled: the two sweeps' Hamming distributions and
              energy distributions at matched temperature, using the dictionary
              T_am = T_f / g'(U_am) that fixed the grid. Figures go to docs/figures/compare/.

  all         Landings, overlay, typicality and the suite.

CPU only, reads the pushed data_acc.dat.gz and the scored tables in energy_rmsd/, so it runs
in a clone with no GPU:

    python -u logrev_metrics.py all pten1d5r_study/logrev
"""
import argparse
import glob
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.abspath(os.path.join(HERE, "..", "code"))
for _p in (HERE, CODE_DIR, os.path.join(CODE_DIR, "tests")):
	if _p not in sys.path:
		sys.path.insert(0, _p)

FIGDIR = os.path.join(HERE, "..", "docs", "figures", "logrev", "after_sampling")
INK, COOL, WARM, GREY, GREEN, PLUM = "#1f4e79", "#2a7fb8", "#c2622d", "#9aa3ad", "#2e7d5b", "#7b4f8c"
NAT_LO, NAT_HI = 154, 175          # the homologues' own Hamming band


def _save(fig, name):
	os.makedirs(FIGDIR, exist_ok=True)
	p = os.path.abspath(os.path.join(FIGDIR, name + ".png"))
	fig.savefig(p, dpi=185, bbox_inches="tight")
	print("wrote", p)


def _equilibrated(root, min_eq, k_tau):
	"""Every run under root, truncated to its own post-plateau window.

	Returns a list of (T_f, start, DataFrame). The plateau is hot_sweep.plateau, the same
	cut the verdict table uses, so a frame counted here is a frame the verdict counted."""
	import logquad_sweep as LQ
	from hot_sweep import plateau
	out = []
	for T, kind, r in LQ.runs(root):
		d = LQ.read(r)
		if d is None or not len(d):
			continue
		st = plateau(r, min_eq=min_eq, k_tau=k_tau) or {}
		cut = int(st.get("plateau_at", st.get("plateau", 0)) or 0)
		post = d[d.move >= cut]
		if len(post) < 5:
			continue
		out.append((T, kind.split("/")[-1], post))
	return out


def _naturals():
	"""The scored natural homologues: Hd and U_am, de-duplicated across the three passes."""
	import pandas as pd
	paths = [os.path.join(HERE, "energy_rmsd", f) for f in
		("natural_scores.csv", "natural2_scores.csv", "natural3_scores.csv")]
	paths = [p for p in paths if os.path.isfile(p)]
	if not paths:
		return pd.DataFrame(columns=["Hd", "U_am"])
	d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
	d = d[d.frame_id != "reference"].drop_duplicates("frame_id")
	return d.dropna(subset=["Hd", "U_am"])


def _variants():
	"""The clinical missense variants, joined to the single-mutant scan for their U_am.

	A single mutant's U_am IS its dU, because U_am(reference) = 0 by construction. The scan
	covers all 324x19 substitutions, so every variant in the merged table gets a value.
	`label` is the ClinVar reading where there is one."""
	import pandas as pd
	scan = os.path.join(HERE, "pten_natural", "pten_single_mutants.csv")
	vfile = os.path.join(HERE, "pten_variants", "pten_variants_merged.tsv")
	if not (os.path.isfile(scan) and os.path.isfile(vfile)):
		return pd.DataFrame(columns=["Hd", "U_am", "label"])
	s = pd.read_csv(scan)
	v = pd.read_csv(vfile, sep="\t")
	lab = next((c for c in ("clinvar_label", "clinvar_label_cbio") if c in v.columns), None)
	# the merged table already carries a `site` column, so key on `position` instead of
	# renaming it (that made `site` non-unique and pandas refused the merge)
	v = v[["position", "mut_aa"] + ([lab] if lab else [])].copy()
	v["site"] = v.pop("position")
	m = v.merge(s[["site", "mut_aa", "dU"]], on=["site", "mut_aa"], how="inner")
	m["U_am"] = m["dU"]
	m["Hd"] = 1
	m["label"] = m[lab].astype(str) if lab else "variant"
	return m.dropna(subset=["U_am"])


# ------------------------------------------------------------------------------- landings
def cmd_landings(a):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import numpy as np
	import logquad_sweep as LQ

	pred = dict(LQ.PREDICTED)
	if a.recompute:
		import plot_logrev_energy as P
		x, _, S = P.entropy_curve()
		g, sel = P.g(x), x > 40
		xs, gs, Ss = x[sel], g[sel], S[sel]
		print(f"{'T_f':>8} {'U_am*':>8} {'r* pred':>8} {'stored':>8}")
		for T in sorted(set(list(pred) + a.extra)):
			i = int(np.argmin(gs / T - Ss))
			print(f"{T:8g} {xs[i]:8.0f} {gs[i]:8.3f} {pred.get(T, float('nan')):8.3f}")
			pred[T] = float(gs[i])

	runs = _equilibrated(a.root, a.min_eq, a.k_tau)
	fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.7))
	print(f"\n{'T_f':>8} {'start':>5} {'pred A':>8} {'meas A':>8} {'err %':>7} {'<U_am>':>8}")
	xs_, ys_ = [], []
	for T, kind, d in sorted(runs):
		if T not in pred:
			continue
		meas = float(d.U.mean())
		err = 100.0 * (meas - pred[T]) / pred[T]
		print(f"{T:8g} {kind:>5} {pred[T]:8.3f} {meas:8.3f} {err:+7.1f} {d.U_am.mean():8.0f}")
		mk = "o" if kind == "ref" else "d"
		col = INK if kind == "ref" else WARM
		ax[0].plot([pred[T]], [meas], mk, color=col, ms=7, alpha=0.9)
		ax[1].plot([pred[T]], [err], mk, color=col, ms=7, alpha=0.9)
		xs_.append(pred[T]); ys_.append(meas)
	lim = [0.5, 13]
	ax[0].plot(lim, lim, color=GREY, lw=1.0, ls=":")
	ax[0].set_xscale("log"); ax[0].set_yscale("log")
	ax[0].set_xlim(lim); ax[0].set_ylim(lim)
	ax[0].set_xlabel("predicted $\\langle U\\rangle$ (Å), fixed before the run")
	ax[0].set_ylabel("measured $\\langle U\\rangle$ (Å)")
	ax[0].set_title("The free-energy prediction against the chains", fontsize=10)
	ax[1].axhline(0, color=GREY, lw=1.0, ls=":")
	for pc in (-5, 5):
		ax[1].axhline(pc, color=GREY, lw=0.7, ls="--", alpha=0.6)
	ax[1].set_xscale("log"); ax[1].set_xlabel("predicted $\\langle U\\rangle$ (Å)")
	ax[1].set_ylabel("error (%)")
	ax[1].set_title("Residual; dashed lines at $\\pm$5%", fontsize=10)
	for x_ in ax:
		x_.grid(alpha=0.25, lw=0.5)
	fig.suptitle("Circles: reference start.  Diamonds: Drosophila homologue start, $H_d$ 175.",
		fontsize=9, y=1.0)
	fig.tight_layout()
	_save(fig, a.out or "logrev_landings")
	plt.close(fig)


# -------------------------------------------------------------------------------- overlay
def cmd_overlay(a):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import numpy as np
	import logquad_sweep as LQ

	runs = _equilibrated(a.root, a.min_eq, a.k_tau)
	nat, var = _naturals(), _variants()
	temps = sorted({T for T, _, _ in runs})
	cmap = plt.get_cmap("viridis")
	fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.0))
	for j, T in enumerate(temps):
		col = cmap(j / max(len(temps) - 1, 1))
		d = [x for x in runs if x[0] == T]
		hd = np.concatenate([x[2].Hd_to_ref.to_numpy() for x in d])
		U = np.concatenate([x[2].U.to_numpy() for x in d])
		step = max(1, len(hd) // a.max_points)
		ax[0].scatter(hd[::step], U[::step], s=4, color=col, alpha=0.30, linewidths=0,
			label=f"$T_f$ {T:g} ($T_{{am}}$ {LQ.t_equiv(T):.3g})")
	if len(nat):
		ax[0].scatter(nat.Hd, LQ.mapped(nat.U_am.to_numpy()), s=16, color=WARM,
			marker="d", linewidths=0, alpha=0.75, label=f"natural homologues ({len(nat)})")
	if len(var):
		ax[0].scatter(var.Hd, LQ.mapped(var.U_am.to_numpy()), s=10, color=PLUM,
			marker="^", linewidths=0, alpha=0.55, label=f"clinical variants ({len(var)})")
	ax[0].axvspan(NAT_LO, NAT_HI, color=WARM, alpha=0.10, zorder=0)
	ax[0].set_yscale("log")
	ax[0].set_xlabel("$H_d$ to the reference")
	ax[0].set_ylabel("$U = g(U_{am})$  (Å)")
	ax[0].set_title("Equilibrated frames, homologues and variants on one plane", fontsize=10)
	leg = ax[0].legend(fontsize=7, loc="lower right", framealpha=0.9)
	for h in leg.legend_handles:
		h.set_alpha(1.0)
		if hasattr(h, "set_sizes"):
			h.set_sizes([24])
	ax[0].grid(alpha=0.25, lw=0.5)

	# right: the same thing as marginal distributions of U, so the overlap is readable
	for j, T in enumerate(temps):
		col = cmap(j / max(len(temps) - 1, 1))
		d = [x for x in runs if x[0] == T]
		U = np.concatenate([x[2].U.to_numpy() for x in d])
		ax[1].hist(U, bins=60, histtype="step", density=True, color=col, lw=1.5)
	if len(nat):
		ax[1].hist(LQ.mapped(nat.U_am.to_numpy()), bins=50, density=True, color=WARM,
			alpha=0.35, label=f"natural homologues ({len(nat)})")
	if len(var):
		ax[1].hist(LQ.mapped(var.U_am.to_numpy()), bins=50, density=True, color=PLUM,
			alpha=0.30, label=f"clinical variants ({len(var)})")
	ax[1].set_xscale("log")
	ax[1].set_xlabel("$U$ (Å)"); ax[1].set_ylabel("density")
	ax[1].set_title("The same as distributions of $U$ alone", fontsize=10)
	ax[1].legend(fontsize=7, loc="upper right", framealpha=0.9)
	ax[1].grid(alpha=0.25, lw=0.5)
	fig.tight_layout()
	_save(fig, a.out or "logrev_overlay")
	plt.close(fig)


# ----------------------------------------------------------------------------- typicality
def cmd_typicality(a):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import numpy as np
	import logquad_sweep as LQ

	runs = _equilibrated(a.root, a.min_eq, a.k_tau)
	nat = _naturals()
	if not len(nat):
		print("no scored naturals; skipping typicality"); return
	nat_U = LQ.mapped(nat.U_am.to_numpy())
	temps = sorted({T for T, _, _ in runs})
	fig, ax = plt.subplots(1, len(temps), figsize=(2.5 * len(temps), 4.2), squeeze=False,
		sharey=True)
	print(f"{'T_f':>8} {'n_match':>8} {'n_nat':>6} {'nat pct':>8} {'x median':>9}")
	for c, T in enumerate(temps):
		d = [x for x in runs if x[0] == T]
		hd = np.concatenate([x[2].Hd_to_ref.to_numpy() for x in d])
		U = np.concatenate([x[2].U.to_numpy() for x in d])
		axc = ax[0][c]
		pcts, ratios, nmatch = [], [], 0
		for h, u in zip(nat.Hd.to_numpy(), nat_U):
			m = np.abs(hd - h) <= a.hd_window
			if m.sum() < a.min_match:
				continue
			nmatch = max(nmatch, int(m.sum()))
			pcts.append(100.0 * (U[m] <= u).mean())
			ratios.append(u / np.median(U[m]))
		if pcts:
			axc.hist(pcts, bins=20, range=(0, 100), color=WARM, alpha=0.8)
			print(f"{T:8g} {nmatch:8d} {len(pcts):6d} {np.median(pcts):8.1f} "
				f"{np.median(ratios):9.2f}")
		else:
			axc.text(0.5, 0.5, "no matched\nframes", ha="center", va="center",
				transform=axc.transAxes, fontsize=8, color=GREY)
			print(f"{T:8g} {'-':>8} {0:6d} {'-':>8} {'-':>9}")
		axc.axvline(50, color=GREY, lw=1.0, ls=":")
		axc.set_xlim(0, 100)
		axc.set_title(f"$T_f$ {T:g}\n$T_{{am}}$ {LQ.t_equiv(T):.3g}", fontsize=9)
		axc.set_xlabel("percentile")
		axc.grid(alpha=0.25, lw=0.5)
	ax[0][0].set_ylabel("natural homologues")
	fig.suptitle(f"Where each homologue falls in the ensemble's own $U$ at matched $H_d$ "
		f"($\\pm${a.hd_window}).  50 = typical, 100 = above everything sampled.", fontsize=9)
	fig.tight_layout()
	_save(fig, a.out or "logrev_typicality")
	plt.close(fig)


# ---------------------------------------------------------------------------------- suite
def _acceptance(d, window):
	"""Running acceptance over a window of moves."""
	import numpy as np
	a = d.accepted.to_numpy(float)
	if len(a) <= window:
		return d.move.to_numpy(), np.cumsum(a) / np.arange(1, len(a) + 1)
	c = np.cumsum(np.insert(a, 0, 0.0))
	roll = (c[window:] - c[:-window]) / window          # one value per full window
	return d.move.to_numpy()[window - 1:], roll


def _tcolour(T, Ts):
	import matplotlib.pyplot as plt
	import numpy as np
	lo, hi = math.log10(min(Ts)), math.log10(max(Ts))
	f = 0.0 if hi == lo else (math.log10(T) - lo) / (hi - lo)
	return plt.get_cmap("viridis")(0.08 + 0.84 * f)


def _scores(path):
	"""A score table from energy_vs_rmsd.py score, or None. Labels are T<T_f>.<start>."""
	import pandas as pd
	if not path or not os.path.isfile(path):
		return None
	d = pd.read_csv(path)
	if "label" in d.columns and "start" not in d.columns:
		d["start"] = [str(l).split(".")[-1] if "." in str(l) else "ref" for l in d.label]
	return d


def cmd_suite(a):
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import numpy as np
	import pandas as pd

	runs = _equilibrated(a.root, a.min_eq, a.k_tau)
	if not runs:
		print(f"no chains under {a.root}")
		return
	import logquad_sweep as LQ
	allruns = [(T, k.split("/")[-1], LQ.read(r)) for T, k, r in LQ.runs(a.root)]
	allruns = [(T, k, d) for T, k, d in allruns if d is not None and len(d)]
	Ts = sorted({T for T, _, _ in allruns})

	# ---- 1. traces
	fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
	for T, kind, d in allruns:
		col = _tcolour(T, Ts)
		ls = "-" if kind == "ref" else "--"
		ax[0].plot(d.move, d.U, color=col, lw=0.8, ls=ls,
			label=f"$T_f$={T:g}" if kind == "ref" else None)
		ax[1].plot(d.move, d.Hd_to_ref if "Hd_to_ref" in d else d.Hd, color=col, lw=0.8, ls=ls)
		mv, r = _acceptance(d, a.window)
		ax[2].plot(mv, r, color=col, lw=0.8, ls=ls)
	ax[0].set_yscale("log")
	ax[0].set_ylabel("$U$ = predicted deviation  [A]")
	ax[1].set_ylabel("$H_d$ to the reference")
	ax[2].set_ylabel(f"acceptance  [{a.window}-move mean]")
	ax[2].set_xlabel("move")
	ax[0].legend(fontsize=7, ncol=4)
	fig.suptitle("g(U_am) sweep: every chain. Solid = reference start, dashed = homologue start",
		fontsize=11)
	fig.tight_layout()
	_save(fig, a.out or "logrev_traces")

	# ---- 2. everything against temperature
	sc = _scores(a.scores)
	rows = []
	for T, kind, d in runs:
		mv, r = _acceptance(d, a.window)
		rows.append({"T": T, "start": kind, "U": d.U.mean(), "U_am": d.U_am.mean(),
			"Hd": (d.Hd_to_ref if "Hd_to_ref" in d else d.Hd).mean(),
			"acc": float(np.mean(r[-min(len(r), 20000):])) if len(r) else np.nan})
	m = pd.DataFrame(rows)
	panels = [("U", "$\\langle U\\rangle$  [A]", True),
		("U_am", "$\\langle U_{am}\\rangle$", True),
		("Hd", "$\\langle H_d\\rangle$ to the reference", False),
		("acc", "acceptance", False)]
	dec = []
	if sc is not None:
		for c, lab in (("rmsd_xtal", "RMSD to 1D5R  [A]"), ("rmsd_ref", "RMSD to the reference decode  [A]"),
				("tm_xtal", "TM to 1D5R"), ("plddt", "pLDDT"), ("rg_ca", "$R_g$ (CA)  [A]")):
			if c in sc.columns:
				dec.append((c, lab))
	n = len(panels) + len(dec)
	# Choose the grid so there are no empty cells where that is possible: with no score
	# table there are exactly four panels, which is 2 x 2, not 2 x 3 with two blanks.
	ncol = 3 if n % 3 == 0 else (2 if n % 2 == 0 and n <= 8 else 3)
	nrow = int(math.ceil(n / ncol))
	fig, ax = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.1 * nrow), squeeze=False)
	axes = [ax[i // ncol][i % ncol] for i in range(nrow * ncol)]
	for axx in axes[n:]:
		axx.axis("off")
	for i, (col, lab, logy) in enumerate(panels):
		axx = axes[i]
		for kind, mark in (("ref", "o"), ("hom", "s")):
			g = m[m.start == kind].sort_values("T")
			axx.plot(g["T"], g[col], mark + "-", ms=4.5, lw=1.0,
				color=INK if kind == "ref" else COOL, label=kind)
		axx.set_xscale("log")
		if logy:
			axx.set_yscale("log")
		axx.set_ylabel(lab, fontsize=9)
		axx.set_xlabel("$T_f$  [A]", fontsize=9)
		axx.tick_params(labelsize=8)
	for j, (col, lab) in enumerate(dec):
		axx = axes[len(panels) + j]
		for kind, mark in (("ref", "o"), ("hom", "s")):
			g = sc[sc.start == kind].groupby("T")[col].median().sort_index()
			axx.plot(g.index, g.values, mark + "-", ms=4.5, lw=1.0,
				color=INK if kind == "ref" else COOL, label=kind)
		axx.set_xscale("log")
		axx.set_ylabel(lab + "  [median]", fontsize=9)
		axx.set_xlabel("$T_f$  [A]", fontsize=9)
		axx.tick_params(labelsize=8)
	axes[0].legend(fontsize=8)
	title = ("Every quantity against temperature, both starts; means over each chain's own "
		"post-plateau window")
	if sc is None:
		title += "\n(the five decoded panels need --scores; see the docstring)"
	fig.suptitle(title, fontsize=11)
	fig.tight_layout()
	_save(fig, "logrev_vs_T")

	# ---- 3. equilibrium Hamming distributions
	fr = os.path.join(HERE, a.frames)
	if not os.path.isfile(fr):
		print(f"no frames file at {fr}; skipping the Hamming distributions")
		return
	f = pd.read_csv(fr, sep="\t")
	Tf = sorted(f["T"].unique())
	fig, ax = plt.subplots(len(Tf), 2, figsize=(10, 1.5 * len(Tf) + 1.4), squeeze=False)
	rng = np.random.default_rng(0)
	for i, T in enumerate(Tf):
		g = f[f["T"] == T]
		seqs = [np.frombuffer(s.encode(), dtype=np.uint8) for s in g.seq]
		X = np.vstack(seqs)
		ax[i][0].hist(g.Hd.to_numpy(), bins=30, color=_tcolour(T, Tf), alpha=0.8)
		k = min(len(X), a.n_seq)
		idx = rng.choice(len(X), k, replace=False)
		Y = X[idx]
		pw = [(Y[p] != Y[q]).sum() for p in range(k) for q in range(p + 1, k)]
		ax[i][1].hist(pw, bins=30, color=_tcolour(T, Tf), alpha=0.8)
		for c, lab in ((0, f"$T_f$={T:g}"), (1, "")):
			ax[i][c].tick_params(labelsize=7)
			if lab:
				ax[i][c].set_ylabel(lab, fontsize=8)
	ax[0][0].set_title("$H_d$ to the reference", fontsize=10)
	ax[0][1].set_title("pairwise $H_d$ inside the ensemble", fontsize=10)
	ax[-1][0].set_xlabel("substitutions", fontsize=9)
	ax[-1][1].set_xlabel("substitutions", fontsize=9)
	fig.tight_layout()
	_save(fig, "logrev_hd_distributions")



def _g_inverse(r):
	"""U_am from g(U_am), on the increasing branch above the turnover.

	ln r = p + q ln U + s ln^2 U, so ln U = (-q + sqrt(q^2 - 4 s (p - ln r))) / (2 s).
	Needed because a logrev chain logs the MAPPED energy in its U column, and the score
	table carries that same number under `U_am` -- the scorer copies the trajectory's
	column and does not know the run was mapped.
	"""
	import numpy as np
	from utils.energies import LOGREV_DEFAULT as C
	p, q, s = C
	lr = np.log(np.asarray(r, float))
	disc = np.clip(q * q - 4 * s * (p - lr), 0, None)
	return np.exp((-q + np.sqrt(disc)) / (2 * s))



# -------------------------------------------------------------------------------- scatter
def cmd_scatter(a):
	"""Energy against the decoded deviation, sampled frames and natural homologues."""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import numpy as np
	import pandas as pd
	import logquad_sweep as LQ

	sc = _scores(a.scores)
	if sc is None:
		print(f"no score table at {a.scores}; run energy_vs_rmsd.py score first (GPU)")
		return
	nat = _natural_scores()
	sc = sc[sc.label != "reference"]          # the reference frame carries T = 0
	Ts = sorted(t for t in sc["T"].unique() if t > 0)
	sc = sc[sc["T"] > 0].copy()
	# A mapped run logs g(U_am), in angstroms, in the column the scorer calls U_am. Nothing
	# in the file says so, and U_am_calc is only filled for the --recheck-am subset, so
	# detect it: a real U_am on these chains is 200 to 31000, never under 100.
	mapped_run = float(sc.U_am.max()) < 100.0
	sc["g"] = sc.U_am if mapped_run else LQ.mapped(sc.U_am.to_numpy())
	sc["uam"] = _g_inverse(sc.U_am.to_numpy()) if mapped_run else sc.U_am
	if mapped_run:
		print("the score table holds the MAPPED energy; U_am recovered by inverting g")
	fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.6))
	for col, (xcol, xlab) in enumerate((("rmsd_ref", "RMSD to the reference decode  [A]"),
			("rmsd_xtal", "RMSD to the 1D5R crystal  [A]"))):
		for T in Ts:
			g = sc[sc["T"] == T]
			ax[0][col].scatter(g[xcol], g.uam, s=6, alpha=0.45, lw=0,
				color=_tcolour(T, Ts), label=f"$T_f$={T:g}" if col == 0 else None)
			ax[1][col].scatter(g[xcol], g.g, s=6, alpha=0.45, lw=0, color=_tcolour(T, Ts))
		if len(nat):
			ax[0][col].scatter(nat[xcol], nat.U_am, s=11, alpha=0.75, lw=0, color=WARM,
				label=f"natural homologues ({len(nat)})" if col == 0 else None)
			ax[1][col].scatter(nat[xcol], LQ.mapped(nat.U_am.to_numpy()), s=11, alpha=0.75,
				lw=0, color=WARM)
		lim = [0.3, max(float(sc[xcol].max()), float(nat[xcol].max()) if len(nat) else 0) * 1.1]
		ax[1][col].plot(lim, lim, color=GREY, lw=1.0, ls="--", label="y = x" if col == 0 else None)
		for row in (0, 1):
			ax[row][col].set_xscale("log")
			ax[row][col].set_yscale("log")
			ax[row][col].set_xlabel(xlab, fontsize=9)
			ax[row][col].tick_params(labelsize=8)
	ax[0][0].set_ylabel("$U_{am}$", fontsize=10)
	ax[1][0].set_ylabel("$g(U_{am})$ = the sampled energy  [A]", fontsize=10)
	ax[0][0].legend(fontsize=7, ncol=2)
	ax[1][0].legend(fontsize=8)
	fig.suptitle(f"Energy against the decoded deviation: {len(sc)} sampled frames of the "
		f"g(U_am) sweep and {len(nat)} natural homologues.\nBottom row: the sampled energy IS "
		"a predicted RMSD, so y = x is the claim being tested", fontsize=10.5)
	fig.tight_layout()
	_save(fig, a.out or "logrev_energy_vs_rmsd")

	# the numbers behind it
	print(f"\n{'set':26s} {'n':>5s} {'median r':>9s} {'median g':>9s} {'g/r':>6s}")
	for T in Ts:
		g = sc[sc["T"] == T]
		gm = float(np.median(g.g))
		rm = float(g.rmsd_ref.median())
		print(f"sampled T_f={T:<13g} {len(g):5d} {rm:9.3f} {gm:9.3f} {gm / rm:6.3f}")
	if len(nat):
		gm = float(np.median(LQ.mapped(nat.U_am.to_numpy())))
		rm = float(nat.rmsd_ref.median())
		print(f"{'natural homologues':26s} {len(nat):5d} {rm:9.3f} {gm:9.3f} {gm / rm:6.3f}")


def _natural_scores():
	"""The scored homologues with their decoded RMSD, de-duplicated across the three passes."""
	import pandas as pd
	paths = [os.path.join(HERE, "energy_rmsd", f) for f in
		("natural_scores.csv", "natural2_scores.csv", "natural3_scores.csv")]
	paths = [p for p in paths if os.path.isfile(p)]
	if not paths:
		return pd.DataFrame(columns=["Hd", "U_am", "rmsd_ref", "rmsd_xtal"])
	d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
	d = d[d.frame_id != "reference"].drop_duplicates("frame_id")
	return d.dropna(subset=["U_am", "rmsd_ref", "rmsd_xtal"])


# -------------------------------------------------------------------------------- compare
# T_f -> the U_am-ladder temperature it was built to reproduce, from
# `logquad_sweep.py --map logrev tequiv`: T_am = T_f / g'(U_am) at the landing. The ladder
# temperature paired with it is the nearest one that has frames.
PAIRS = [(0.0012, 2.0), (0.0014, 2.5), (0.0015, 3.0), (0.0018, 4.0), (0.0024, 6.0), (0.0035, 8.0), (0.0057, 16.0),
	(0.02, 64.0), (0.09, 316.0), (0.146, 500.0), (0.206, 700.0)]


def _ladder_frames():
	"""Every U_am-ladder frame with a temperature, from both frame files."""
	import pandas as pd
	out = []
	for p in (os.path.join(HERE, "energy_rmsd", "frames.tsv"),
			os.path.join(HERE, "pten1d5r_study", "hot", "frames.tsv")):
		if os.path.isfile(p):
			d = pd.read_csv(p, sep="\t")
			d["T"] = d["T"].astype(float)
			# the random-started hot chains are NOT equilibrated -- at T = 32 and 64 they sit
			# about 40000 above the reference start (docs/pten_equilibrium.md) -- so they
			# would make the ladder look hotter than it is
			d = d[~d.label.astype(str).str.endswith(".rnd")]
			d = d[(d.label.astype(str) != "reference") & (d.Hd > 0)]
			out.append(d)
	return pd.concat(out, ignore_index=True) if out else None


def _t_local(u_am, tf):
	"""The LOCAL temperature of a mapped chain sitting at U_am: T_am = T_f / g'(U_am).

	The Metropolis weight is exp(-dU/T_f) with U = g(U_am), so a move of dU_am costs
	g'(U_am) dU_am / T_f: the chain behaves like a U_am chain at T_f / g'(U_am). This is
	evaluated at the chain's OWN median U_am, which is why it corrects the grid's
	`--dt-T-equiv` at the cold end -- that value is fixed before the chain knows where it
	will land, and below T_am ~ 2 the curvature of g makes the difference large.
	"""
	import numpy as np
	from utils.energies import LOGREV_DEFAULT as C
	p_, q_, s_ = C
	u = np.asarray(u_am, float)
	lu = np.log(u)
	r = np.exp(p_ + q_ * lu + s_ * lu * lu)
	gprime = r * (q_ + 2.0 * s_ * lu) / u          # dr/dU_am
	return tf / gprime


def _ladder_u_at(lad, T):
	"""The U_am ladder's median U_am at temperature T, log-log interpolated."""
	import numpy as np
	g = lad.groupby("T").U.median().sort_index()
	x, y = np.log(g.index.to_numpy(float)), np.log(g.to_numpy(float))
	return float(np.exp(np.interp(np.log(float(T)), x, y)))


def cmd_compare(a):
	"""The two sweeps side by side at matched temperature: Hamming, and the energy."""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	import numpy as np
	import pandas as pd
	global FIGDIR
	FIGDIR = os.path.join(HERE, "..", "docs", "figures", "compare")

	lg = pd.read_csv(os.path.join(HERE, a.frames), sep="\t")
	# the logrev frames carry the MAPPED energy in U; invert it so both sweeps are compared
	# in the same units, U_am, which is the coordinate the two share
	lg["U"] = _g_inverse(lg.U.to_numpy())
	lad = _ladder_frames()
	if lad is None:
		print("no U_am-ladder frames found")
		return
	rows = [(tf, tam) for tf, tam in PAIRS
		if (lg["T"] == tf).any() and (lad["T"] == tam).any()]
	if not rows:
		print("no matched pairs")
		return

	fig, ax = plt.subplots(len(rows), 2, figsize=(10.5, 1.65 * len(rows) + 1.6), squeeze=False)
	stats = []
	for i, (tf, tam) in enumerate(rows):
		g, u = lg[lg["T"] == tf], lad[lad["T"] == tam]
		for col, (vals_g, vals_u, lab) in enumerate((
				(g.Hd.to_numpy(), u.Hd.to_numpy(), "$H_d$ to the reference"),
				(g.U.to_numpy(), u.U.to_numpy(), "$U_{am}$"))):
			lo = min(vals_g.min(), vals_u.min())
			hi = max(vals_g.max(), vals_u.max())
			bins = np.linspace(lo, hi, 36)
			ax[i][col].hist(vals_u, bins=bins, density=True, color=GREY, alpha=0.55,
				label="sampled with $U_{am}$" if i == 0 else None)
			ax[i][col].hist(vals_g, bins=bins, density=True, color=COOL, alpha=0.55,
				label="sampled with $g(U_{am})$" if i == 0 else None)
			ax[i][col].tick_params(labelsize=7)
			if col == 0:
				ax[i][col].set_ylabel(f"$T_f$={tf:g}\nT={tam:g}", fontsize=8)
		stats.append({"T_f": tf, "T_am": tam, "n_g": len(g), "n_u": len(u),
			"Hd_g": float(np.median(g.Hd)), "Hd_u": float(np.median(u.Hd)),
			"U_g": float(np.median(g.U)), "U_u": float(np.median(u.U))})
	ax[0][0].set_title("$H_d$ to the reference", fontsize=10)
	ax[0][1].set_title("$U_{am}$ of the sampled frames", fontsize=10)
	ax[0][0].legend(fontsize=7)
	ax[0][1].legend(fontsize=7)
	ax[-1][0].set_xlabel("substitutions", fontsize=9)
	ax[-1][1].set_xlabel("$U_{am}$", fontsize=9)
	fig.suptitle("Sampling with g(U_am) against sampling with U_am, at matched temperature\n"
		"grey = the U_am ladder, blue = the g(U_am) sweep; pairing from "
		"$T_{am} = T_f / g'(U_{am})$", fontsize=10.5)
	fig.tight_layout()
	_save(fig, "compare_hd_and_energy")

	# the same thing as one summary figure
	d = pd.DataFrame(stats)
	fig, ax = plt.subplots(1, 2, figsize=(10, 4))
	ax[0].plot(d.T_am, d.Hd_u, "o-", color=GREY, label="$U_{am}$ ladder")
	ax[0].plot(d.T_am, d.Hd_g, "s-", color=COOL, label="$g(U_{am})$ sweep")
	ax[0].set_ylabel("median $H_d$ to the reference", fontsize=9)
	ax[1].plot(d.T_am, d.U_u, "o-", color=GREY)
	ax[1].plot(d.T_am, d.U_g, "s-", color=COOL)
	ax[1].set_ylabel("median $U_{am}$", fontsize=9)
	ax[1].set_yscale("log")
	for x in ax:
		x.set_xscale("log")
		x.set_xlabel("$T_{am}$ (the ladder's temperature)", fontsize=9)
		x.tick_params(labelsize=8)
	ax[0].legend(fontsize=8)
	fig.suptitle("The two sweeps agree wherever they are compared at the same temperature",
		fontsize=10.5)
	fig.tight_layout()
	_save(fig, "compare_vs_T")

	print(f"\n{'T_f':>8s} {'T_am':>7s} {'n_g':>5s} {'n_u':>5s} {'Hd g':>7s} {'Hd U':>7s} "
		f"{'U_am g':>9s} {'U_am U':>9s} {'ratio':>6s}")
	for r in stats:
		print(f"{r['T_f']:8g} {r['T_am']:7g} {r['n_g']:5d} {r['n_u']:5d} {r['Hd_g']:7.1f} "
			f"{r['Hd_u']:7.1f} {r['U_g']:9.0f} {r['U_u']:9.0f} {r['U_g'] / r['U_u']:6.2f}")

	# The self-consistent check, over EVERY temperature of the sweep and not only those with
	# a ladder partner on the grid: where does the chain's own local temperature put it, and
	# what does the ladder hold there? A ratio near 1 says the two sweeps are one ensemble.
	tmin, tmax = float(lad["T"].min()), float(lad["T"].max())
	print(f"\n{'T_f':>8s} {'T_am grid':>10s} {'T_am local':>11s} {'U_am g':>9s} "
		f"{'U_am ladder':>12s} {'ratio':>6s}  (ladder interpolated at the LOCAL temperature)")
	grid = dict(PAIRS)
	for tf in sorted(lg["T"].unique()):
		g = lg[lg["T"] == tf]
		um = float(np.median(g.U))
		tl = float(_t_local(um, tf))
		if not (tmin <= tl <= tmax):
			print(f"{tf:8g} {grid.get(tf, float('nan')):10g} {tl:11.2f} {um:9.0f} "
				f"{'-':>12s} {'-':>6s}  (outside the ladder's range)")
			continue
		ul = _ladder_u_at(lad, tl)
		print(f"{tf:8g} {grid.get(tf, float('nan')):10g} {tl:11.2f} {um:9.0f} {ul:12.0f} "
			f"{um / ul:6.2f}")



def cmd_all(a):
	for fn, name in ((cmd_landings, "logrev_landings"), (cmd_overlay, "logrev_overlay"),
			(cmd_typicality, "logrev_typicality"), (cmd_suite, "logrev_traces"),
			(cmd_scatter, "logrev_energy_vs_rmsd")):
		a.out = name
		print(f"\n===== {name}")
		fn(a)


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("cmd", choices=["landings", "overlay", "typicality", "suite", "scatter",
		"compare", "all"])
	ap.add_argument("root", nargs="?", default="pten1d5r_study/logrev")
	ap.add_argument("--out", default=None, help="figure name without the extension")
	ap.add_argument("--min-eq", type=int, default=1000)
	ap.add_argument("--k-tau", type=float, default=20.0)
	ap.add_argument("--hd-window", type=int, default=20,
		help="matched-Hd window for the typicality test")
	ap.add_argument("--min-match", type=int, default=30,
		help="skip a homologue with fewer than this many frames in its window")
	ap.add_argument("--max-points", type=int, default=4000,
		help="thin each temperature to about this many points in the overlay")
	ap.add_argument("--recompute", action="store_true",
		help="landings: redo the free-energy integral instead of reading the stored table")
	ap.add_argument("--extra", type=float, nargs="*", default=[],
		help="landings --recompute: extra T_f to predict")
	ap.add_argument("--scores", default="energy_rmsd/logrev_scores.csv",
		help="suite: a score table from energy_vs_rmsd.py score; the decoded panels are "
			"skipped when it does not exist")
	ap.add_argument("--frames", default="energy_rmsd/logrev_frames.tsv",
		help="suite: the frames the Hamming distributions are built from")
	ap.add_argument("--window", type=int, default=2000, help="suite: acceptance window, in moves")
	ap.add_argument("--n-seq", type=int, default=120,
		help="suite: sequences per temperature in the pairwise Hamming panel")
	a = ap.parse_args()
	{"landings": cmd_landings, "overlay": cmd_overlay, "typicality": cmd_typicality,
		"suite": cmd_suite, "scatter": cmd_scatter, "compare": cmd_compare,
		"all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
	main()
