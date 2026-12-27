"""
Sampling with U = f(U_am): the attention energy read as the RMSD (angstroms) that the all-T
log-quadratic fit of 2026-12-11 predicts (fit_u_of_rmsd.py; sampler side in
utils.energies.map_U_am_logquad, flag `run_nsites.py --energy-map logquad`).

  tequiv T [T ...]   the U_am temperature each mapped temperature corresponds to, used for
                     --dt-T-equiv so the proposal matches the U_am chain's there
  smoke DIR          after the GPU smoke test: U == f(U_am) on every logged row, s/move,
                     acceptance against the U_am ladder
  pilot ROOT         the pilot table: per chain acceptance, <U>, <U_am>, <Hd>, drift, s/move,
                     and the gap between the two starts at each T
  verdict ROOT       the equilibrium verdict, SAME RULE AS THE U_am LADDER
                     (pten-equilibrium-verdict-rule, plot_sweep.row_verdict): each chain cut at
                     its own MSER plateau; z = (<U>_ref - <U>_hom) / s.e. with each s.e.
                     inflated by sqrt(tau_U/n); R-hat on the post-plateau tails; PASS when
                     |z| < 2 AND R-hat < 1.05, with N_eff beside it (R-hat's third digit is
                     noise below N_eff ~ 50). U here is the MAPPED energy, which is what the
                     chain samples; U_am is reported beside it.

Directory layout ROOT/T<T>/{ref,hom}: ref starts at the reference (seed 100), hom at the
Drosophila rhopaloa homologue, Hd 175 (seed 300), as on the U_am ladder.

THE MAPPING, and the one thing it predicts before any chain runs. A mapped chain at T_f
behaves, near a state of energy U_am, like a U_am chain at T_eff = T_f / f'(U_am). Each
converged U_am temperature T therefore corresponds to T_f*(T) = f'(<U_am>_T) * T. On the
ladder (medians of the scored frames):

    T_am   1      1.5    2      2.5    3      4      5      8      16     64     316    700   1000
    T_f*   .0022  .0018  .0017  .0017  .0018  .0020  .0022  .0030  .0052  .018   .094   .35   3.5

T_f* is NOT monotone at the cold end: it falls from T=1 to T=2.5 and rises again after. The
falling segment is thermodynamically unstable under the mapped energy, so between
T_f ~ 0.0017 and 0.0022 there are two stable states -- one like the U_am T=1 ensemble
(U_am ~ 50, Hd ~ 19) and one like T=4-5 (U_am ~ 1000, Hd ~ 160) -- and no T_f gives the
T=2-3 ensembles at all. The reason is that f is concave there (r ~ U_am^0.44) while <U_am>
grows only as T^0.5 at the cold end, so the mapped energy is nearly marginal. Expect the two
starts to disagree inside that window FOR A PHYSICAL REASON; the pilot is placed to see it.
"""
import argparse
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

A, B, C = 6.731, 2.285, -0.3271
R_CAP, U_FLOOR = 25.0, 1.0

# (T_f*, T_am) on the WARM branch, from the converged ladder + hot sweep (docstring table).
WARM = [(0.0018, 3), (0.0020, 4), (0.0022, 5), (0.0024, 6), (0.0027, 7), (0.0030, 8),
	(0.0052, 16), (0.0074, 24), (0.0096, 32), (0.0138, 48), (0.0180, 64), (0.0263, 96),
	(0.0348, 128), (0.0528, 192), (0.0941, 316), (0.1854, 500), (0.3525, 700), (3.4876, 1000)]
FP_T1 = 2.19e-3   # f'(<U_am>) at T = 1, for mapped temperatures below the warm branch

# The SAME fit taken in the other direction, ln r = P + Q ln U + S ln^2 U (fit_r_of_uam.py,
# 2026-12-14): the direction to use, see docs/logquad_energy.tex 2.1. Its dictionary is the
# forward one recomputed with g'(<U_am>) and differs mainly at the unfolding end, where the
# forward map's linear continuation above r_cap distorted the response.
P, Q, S = 0.1216, -0.4698, 0.0660
WARM_REV = [(0.00183, 4), (0.00211, 5), (0.00244, 6), (0.00276, 7), (0.00309, 8),
	(0.00567, 16), (0.00819, 24), (0.01065, 32), (0.01550, 48), (0.02034, 64), (0.02967, 96),
	(0.03889, 128), (0.05716, 192), (0.09257, 316), (0.14613, 500), (0.20601, 700),
	(0.30113, 1000)]
GP_T1 = 5.21e-4   # g'(<U_am>) at T = 1
MAP = "logquad"   # set by --map; "logrev" switches f_np and the dictionary
# U_am ladder acceptance (one_pass, whole chain), for comparison at T_equiv
UAM_ACC = {1.0: 0.011, 1.5: 0.028, 2.0: 0.050, 4.0: 0.125, 8.0: 0.212, 16.0: 0.295}


def g_np(U, p=P, q=Q, s=S, u_floor=None):
	"""numpy twin of utils.energies.map_U_am_logrev: r(U_am) fitted in that direction."""
	if u_floor is None:
		u_floor = math.exp(-q / (2. * s))      # the turnover: the map clamps there anyway
	lu = np.log(np.maximum(np.asarray(U, float), max(u_floor, math.exp(-q / (2. * s)))))
	return np.exp(p + q * lu + s * lu * lu)


def mapped(U, u_floor=None):
	"""The active map, whichever --map selected, with the run's own floor if it is known."""
	if MAP == "logrev":
		return g_np(U, u_floor=u_floor)
	return f_np(U, u_floor=u_floor if u_floor is not None else U_FLOOR)


def warm():
	return WARM_REV if MAP == "logrev" else WARM


def f_np(U, a=A, b=B, c=C, r_cap=R_CAP, u_floor=U_FLOOR):
	"""numpy twin of utils.energies.map_U_am_logquad (forward only)."""
	U = np.maximum(np.asarray(U, float), u_floor)
	x_cap = math.log(r_cap)
	U_cap = math.exp(a + b * x_cap + c * x_cap * x_cap)
	slope = r_cap / (U_cap * (b + 2 * c * x_cap))
	with np.errstate(invalid="ignore"):
		r_in = np.exp((-b + np.sqrt(b * b + 4 * c * (np.log(U) - a))) / (2 * c))
	return np.where(U < U_cap, r_in, r_cap + slope * (U - U_cap))


def t_equiv(Tf):
	"""U_am temperature whose proposal a mapped chain at Tf should copy (log-log interpolation
	on the warm branch; below it, the T = 1 slope)."""
	W = warm()
	x = np.log([w[0] for w in W])
	y = np.log([w[1] for w in W])
	if Tf < W[0][0]:
		return Tf / (GP_T1 if MAP == "logrev" else FP_T1)
	if Tf > W[-1][0]:
		return float(W[-1][1] * Tf / W[-1][0])
	return float(np.exp(np.interp(math.log(Tf), x, y)))


def read(run):
	"""The per-move trajectory of a run, or None.

	data.dat on the machine that ran it; in a clone, the pushed file is
	data_acc.dat.gz -- the accepted rows only (compact_data.py). U, U_am and Hd change
	only on an accepted move, so forward-filling the kept rows reproduces every per-move
	series exactly (analyze_nsites.expand_compact says the same for the U_am chains).
	"""
	import gzip
	for name in ("data.dat", "data.dat.gz", "data_acc.dat.gz"):
		p = os.path.join(run, name)
		if not os.path.isfile(p):
			continue
		compact, total = False, None
		op = gzip.open if p.endswith(".gz") else open
		with op(p, "rt") as f:
			for line in f:
				if not line.startswith("#"):
					break
				if line.startswith("# compact: accepted-rows-only"):
					compact = True
				elif line.startswith("# total_moves:"):
					total = int(line.split(":")[1])
		d = pd.read_csv(p, sep="\t", comment="#")
		d = d.drop_duplicates("move", keep="last").sort_values("move").reset_index(drop=True)
		if not compact:
			return d
		total = int(d.move.iloc[-1]) if total is None else total
		full = pd.DataFrame({"move": np.arange(total + 1)})
		out = pd.merge_asof(full, d, on="move", direction="backward")
		# accepted is an event, not a state: it belongs to its own move alone
		out["accepted"] = 0
		out.loc[out.move.isin(d.move[d.accepted == 1]), "accepted"] = 1
		return out
	return None


def s_per_move(run):
	p = os.path.join(run, "run_info.txt")
	if not os.path.isfile(p):
		return float("nan")
	moves = wall = None
	for line in open(p):
		if line.startswith("wall_total_s"):
			wall = float(line.split()[1])
		if line.startswith("# ") and "moves=" in line:
			moves = int(line.split("moves=")[1].split()[0])
	d = read(run)
	return wall / len(d) if wall and d is not None and len(d) else float("nan")


def cmd_tequiv(a):
	for T in a.T:
		print(f"{T:g} {t_equiv(T):.4g}")


def cmd_smoke(a):
	d = read(a.dir)
	assert d is not None, f"no data.dat in {a.dir}"
	floor = next((float(l.split()[1]) for l in open(os.path.join(a.dir, "pars.txt"))
		if l.split() and l.split()[0] == "map_ufloor"), None)
	print(f"u_floor from pars.txt: {floor}")
	pred = mapped(d.U_am.to_numpy(), u_floor=floor)
	err = np.abs(d.U.to_numpy() - pred)
	print(f"{len(d)} rows; U range {d.U.min():.4f}-{d.U.max():.4f} A, U_am {d.U_am.min():.1f}-{d.U_am.max():.1f}")
	print(f"max |U - f(U_am)| = {err.max():.2e} A (median {np.median(err):.1e})")
	ok = err.max() < 2e-3 * max(1.0, d.U.abs().max())
	acc = d.accepted.mean()
	T = next(float(l.split()[1]) for l in open(os.path.join(a.dir, "pars.txt"))
		if l.split() and l.split()[0] == "T")
	Te = t_equiv(T)
	near = min(UAM_ACC, key=lambda t: abs(math.log(t / Te)))
	print(f"T_f {T:g} ~ T_am {Te:.3g}: acceptance {acc:.3f}; U_am ladder at T={near:g}: {UAM_ACC[near]:.3f}")
	print(f"{s_per_move(a.dir):.3f} s/move (U_am chains: 0.112 alone, ~0.135 paired)")
	print("SMOKE TEST", "PASSED" if ok else "FAILED: the logged U is not f(U_am) -- do NOT start the pilot")
	sys.exit(0 if ok else 1)


def runs(root):
	"""(T, start name, directory) for every chain under root, coldest first.

	A temperature directory is anything ending in T<number> -- T0.0019, but also
	runaway_T0.0019 and rfloor_T0.0019 -- and every subdirectory of it that holds a
	trajectory is a chain, named by the subdirectory (ref, hom, eqT2, ...). The group,
	the part of the name before the T, keeps the follow-up runs apart in the table.
	"""
	out = []
	for tdir in sorted(glob.glob(os.path.join(root, "*T*"))):
		base = os.path.basename(tdir)
		try:
			T = float(base[base.rindex("T") + 1:])
		except ValueError:
			continue
		group = base[:base.rindex("T")].rstrip("_")
		for r in sorted(glob.glob(os.path.join(tdir, "*"))):
			if not os.path.isdir(r):
				continue
			if any(os.path.isfile(os.path.join(r, n))
					for n in ("data.dat", "data.dat.gz", "data_acc.dat.gz")):
				kind = os.path.basename(r)
				out.append((T, f"{group}/{kind}" if group else kind, r))
	return sorted(out, key=lambda x: (x[1].split("/")[0], x[0], x[1]))


def cmd_pilot(a):
	rows = []
	for T, kind, r in runs(a.root):
		d = read(r)
		if d is None or len(d) < 20:
			continue
		h = d.iloc[len(d) // 2:]
		q = d.iloc[3 * len(d) // 4:]
		rows.append(dict(T=T, start=kind, moves=int(d.move.iloc[-1]), T_equiv=round(t_equiv(T), 3),
			acc=round(d.accepted.mean(), 3), acc_2nd=round(h.accepted.mean(), 3),
			U0=round(d.U.iloc[0], 3), U_2nd=round(h.U.mean(), 3), U_last_q=round(q.U.mean(), 3),
			U_am_2nd=round(h.U_am.mean(), 0), Hd0=int(d.Hd_to_ref.iloc[0]), Hd_2nd=round(h.Hd_to_ref.mean(), 1),
			Hd_last_q=round(q.Hd_to_ref.mean(), 1), s_move=round(s_per_move(r), 3)))
	t = pd.DataFrame(rows)
	if t.empty:
		print("no pilot chain yet"); return
	pd.set_option("display.width", 250)
	print("== pilot chains (U is the mapped energy, angstroms; 2nd = second half, last_q = last quarter)")
	print(t.to_string(index=False))
	print("\n== the two starts at each T, last quarter: do they meet?")
	t["group"] = [s.split("/")[0] if "/" in s else "" for s in t.start]
	for (grp, T), g in t.groupby(["group", "T"]):
		g = g.copy()
		g.index = [s.split("/")[-1] for s in g.start]
		if len(g) == 2:
			k1, k2 = g.index[0], g.index[1]
			print(f"{grp or 'pilot':10s} T_f {T:<8g} U {k1} {g.U_last_q[k1]:7.3f} {k2} {g.U_last_q[k2]:7.3f}"
				f"  |  Hd {g.Hd_last_q[k1]:6.1f} {g.Hd_last_q[k2]:6.1f}"
				f"  |  U_am {g.U_am_2nd[k1]:7.0f} {g.U_am_2nd[k2]:7.0f}"
				f"  |  acc {g.acc_2nd[k1]:.3f} {g.acc_2nd[k2]:.3f}")
	print("\nReading it: a hot point is 'where folding breaks' when <U> -- itself the predicted RMSD --")
	print("passes ~8 A (the U_am ladder's T=500, TM 0.63) and heads for ~25 A (T=1000, TM 0.25).")
	print("Inside the predicted bistable window (T_f 0.0017-0.0022) the two starts may stay apart.")
	t.to_csv(os.path.join(a.root, "pilot_table.csv"), index=False)


def cmd_verdict(a):
	import hot_sweep as hs
	rows = []
	print(f"{'T_f':>8s} {'T_am~':>6s} {'start':>5s} {'moves':>7s} {'plateau':>8s} {'past':>7s} {'tau_U':>7s} "
		f"{'N_eff':>6s} {'Geweke':>7s} {'<U> A':>8s} {'s.e.':>7s} {'<U_am>':>7s} {'<Hd>':>6s} {'acc':>6s}")
	by_T = {}
	for T, kind, r in runs(a.root):
		p = hs.plateau(r, min_eq=a.min_eq, k_tau=a.k_tau)
		if p is None:
			continue
		d = read(r)
		post = d[d.move >= p["plateau_at"]]
		by_T.setdefault(T, {})[kind] = (p, post.U.to_numpy(), post.U_am.mean())
		print(f"{T:8g} {t_equiv(T):6.3g} {kind:>5s} {p['moves']:7d} {p['plateau_at']:8d} {p['post']:7d} "
			f"{p['tau_U']:7.0f} {p['N_eff']:6.1f} {p['z']:+7.2f} {p['U']:8.3f} {p['U_se']:7.3f} "
			f"{post.U_am.mean():7.0f} {p['Hd']:6.1f} {p['acc']:6.3f}  {'plateau ok' if p['ok'] else p['why']}")
	print(f"\n{'T_f':>8s} {'z<U>':>6s} {'R-hat':>7s} {'n':>7s} {'N_eff':>6s}  verdict")
	for T in sorted(by_T):
		k = by_T[T]
		if not {"ref", "hom"} <= set(k):
			print(f"{T:8g}  one start only"); continue
		(pr, ur, _), (ph, uh, _) = k["ref"], k["hom"]
		se = math.hypot(pr["U_se"], ph["U_se"])
		z = (pr["U"] - ph["U"]) / se if se else float("nan")
		rh, n = hs.rhat_of([ur, uh])
		neff = n / max(pr["tau_U"], ph["tau_U"]) if n else float("nan")
		ok = abs(z) < 2 and rh < 1.05
		why = "PASS" if ok else (f"<U> differs by {abs(z):.1f} s.e." if not abs(z) < 2 else f"R-hat {rh:.3f} >= 1.05")
		rows.append(dict(T=T, T_equiv=t_equiv(T), z_U=z, rhat=rh, n=n, N_eff=neff, verdict=why,
			U_ref=pr["U"], U_hom=ph["U"], Hd_ref=pr["Hd"], Hd_hom=ph["Hd"]))
		print(f"{T:8g} {z:+6.1f} {rh:7.3f} {n:7d} {neff:6.1f}  {why}")
	if rows:
		pd.DataFrame(rows).to_csv(os.path.join(a.root, "equilibrium_status.csv"), index=False)
	print("\nSame rule as the U_am ladder: PASS needs |z| < 2 on <U>_ref - <U>_hom (tau-corrected s.e.)")
	print("AND R-hat < 1.05. Below N_eff ~ 50 R-hat's third digit is noise; z is the sharper test.")


def cmd_figures(a):
	"""The usual metric suite for a sweep directory: both starts of every T_f on one page.

	Four rows -- the energy in angstroms with the free-energy prediction, the Hamming
	distance to the reference with the natural band, the running acceptance, and the
	equilibrium histogram of U -- and one column per temperature. Everything is read from
	the pushed data_acc.dat.gz, so this is CPU work in a clone.
	"""
	import matplotlib
	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	from hot_sweep import plateau

	rs = runs(a.root)
	temps = sorted({T for T, _, _ in rs})
	colour = {"ref": "#1f4e79", "hom": "#c2622d"}
	fig, ax = plt.subplots(4, len(temps), figsize=(3.4 * len(temps), 10.5), squeeze=False)
	for c, T in enumerate(temps):
		for _, kind, r in [x for x in rs if x[0] == T]:
			d = read(r)
			if d is None or not len(d):
				continue
			k = kind.split("/")[-1]
			col = colour.get(k, "#555555")
			st = plateau(r, min_eq=a.min_eq, k_tau=a.k_tau) or {}
			eq = int(st.get("plateau", 0) or 0)
			ax[0][c].plot(d.move, d.U, lw=0.7, color=col, label=k)
			ax[0][c].axvline(eq, color=col, lw=0.6, ls=":")
			ax[1][c].plot(d.move, d.Hd_to_ref, lw=0.7, color=col)
			acc = d.acc_rate if "acc_rate" in d.columns else d.accepted.cumsum() / np.maximum(d.move, 1)
			ax[2][c].plot(d.move, acc, lw=0.8, color=col)
			tail = d.U[d.move >= eq]
			ax[3][c].hist(tail, bins=40, histtype="step", color=col, density=True)
		pred = _predicted_U(T)
		if pred is not None:
			ax[0][c].axhline(pred, color="#999999", lw=1.0, ls="--")
			ax[3][c].axvline(pred, color="#999999", lw=1.0, ls="--")
		ax[0][c].set_title(f"$T_f$ = {T:g} A  ($T_{{am}}$ ~ {t_equiv(T):.3g})", fontsize=9)
		for row, lab in enumerate(("$U$ = predicted deviation (A)", "$H_d$ to the reference",
				"acceptance (running)", "")):
			ax[row][c].tick_params(labelsize=7)
			if c == 0:
				ax[row][c].set_ylabel(lab, fontsize=8)
		ax[3][c].set_xlabel("$U$ at equilibrium (A)", fontsize=8)
		for row in range(3):
			ax[row][c].set_xlabel("move", fontsize=8)
	ax[0][0].legend(fontsize=7)
	ax[3][0].set_ylabel("density", fontsize=8)
	fig.suptitle(f"{os.path.basename(a.root)}: both starts at every $T_f$. Dotted = each "
		f"chain's plateau, dashed grey = the free-energy prediction", fontsize=10, y=1.0)
	fig.tight_layout()
	out = os.path.join(HERE, a.out) if not os.path.isabs(a.out) else a.out
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	fig.savefig(out, dpi=170, bbox_inches="tight")
	plt.close(fig)
	print("wrote", out)


def _predicted_U(Tf):
	"""<U> at the minimum of F(U) = g(U)/T_f - S(U), the same prediction the sweep was
	designed around; None if the entropy table is not available."""
	try:
		return PREDICTED[min(PREDICTED, key=lambda t: abs(t - Tf))] if abs(
			min(PREDICTED, key=lambda t: abs(t - Tf)) - Tf) / Tf < 0.05 else None
	except Exception:  # noqa: BLE001
		return None


# The free-energy minima the production grid was chosen from (docs/energy_in_angstroms.tex).
PREDICTED = {0.0007: 0.503, 0.0009: 0.522, 0.001: 0.541, 0.0012: 0.635, 0.0014: 0.753, 0.0015: 0.837, 0.0018: 0.992,
	0.0024: 1.249, 0.0035: 1.480, 0.0057: 1.792,
	0.02: 2.732, 0.09: 5.808, 0.146: 8.097, 0.206: 10.103}
# Each is argmin_U [ g(U)/T_f - S(U) ] over U_am > 40, with S from the measured U_am
# ladder (plot_logrev_energy.entropy_curve) -- i.e. fixed BEFORE the chains were run.
# Reproduce with `logrev_metrics.py landings --recompute`.


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("--map", choices=["logquad", "logrev"], default="logquad",
		help="which direction of the fit the runs used: logrev is r(U_am) fitted directly "
		"(the one to use), logquad the inverted U_am(r) fit of the 12-12/12-14 runs")
	sub = ap.add_subparsers(dest="cmd", required=True)
	s = sub.add_parser("tequiv"); s.add_argument("T", type=float, nargs="+"); s.set_defaults(fn=cmd_tequiv)
	s = sub.add_parser("smoke"); s.add_argument("dir"); s.set_defaults(fn=cmd_smoke)
	s = sub.add_parser("pilot"); s.add_argument("root"); s.set_defaults(fn=cmd_pilot)
	s = sub.add_parser("figures"); s.add_argument("root")
	s.add_argument("--out", default="../docs/figures/logrev/after_sampling/logrev_chains.png")
	s.add_argument("--min-eq", type=int, default=1000)
	s.add_argument("--k-tau", type=float, default=20.0)
	s.set_defaults(fn=cmd_figures)
	s = sub.add_parser("verdict"); s.add_argument("root")
	s.add_argument("--min-eq", type=int, default=1000); s.add_argument("--k-tau", type=float, default=20.0)
	s.set_defaults(fn=cmd_verdict)
	a = ap.parse_args()
	global MAP
	MAP = a.map
	a.fn(a)


if __name__ == "__main__":
	main()
