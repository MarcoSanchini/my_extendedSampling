"""The metric suite for the g(U_am) sweep, plus the comparison with the natural homologues
and the clinical variants.

The chain panels themselves already exist:

    python -u logquad_sweep.py --map logrev figures pten1d5r_study/logrev \
        --out ../docs/figures/logrev/logrev_chains.png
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

  all         All three.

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

FIGDIR = os.path.join(HERE, "..", "docs", "figures", "logrev")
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


def cmd_all(a):
	for fn, name in ((cmd_landings, "logrev_landings"), (cmd_overlay, "logrev_overlay"),
			(cmd_typicality, "logrev_typicality")):
		a.out = name
		print(f"\n===== {name}")
		fn(a)


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("cmd", choices=["landings", "overlay", "typicality", "all"])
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
	a = ap.parse_args()
	{"landings": cmd_landings, "overlay": cmd_overlay, "typicality": cmd_typicality,
		"all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
	main()
