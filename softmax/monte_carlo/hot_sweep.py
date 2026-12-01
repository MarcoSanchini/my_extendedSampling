"""
The hot end of the PTEN ladder: where do equilibrium sequences stop folding to the reference?

The equilibrated ladder stops at T = 16, and there the decode never leaves the fold (CA RMSD
to 1D5R 2.3 A at Hd ~250, energy_rmsd/). This sweep goes hotter, from T = 16 to T = 1000, and
runs each chain only as long as it needs: a chain is extended in segments until a SINGLE-CHAIN
plateau test passes and enough moves have been collected past the plateau.

Subcommands
  frames  CPU. Frames evenly spaced over the whole of every sweep chain that exists, for
          energy_vs_rmsd.py score (decoded RMSD, TM, pLDDT, Rg against time).
  run     GPU, on astaroth. Runs or --resumes every chain of SWEEP, two at a time (two
          concurrent 324-aa chains are 1.2-1.5x the throughput of one), each to its next
          segment, re-tests it, and keeps going until it passes or reaches --max-moves.
  status  CPU, anywhere the data.dat(.gz) files are. The plateau table for every chain
          that exists, plus the gap between the two starts at each T where both exist.

The plateau test, per chain, on U (Hd saturates near 300 at these temperatures and is a poor
convergence coordinate there, as R-hat_Hd already showed on 2026-11-12):
  1. MSER truncation (White 1997): the start of the plateau is the cut d that minimises the
     standard error of the mean of what is left, searched over the first half of the chain in
     100-move batches. A cut pinned at the half-way limit means the transient is still running.
  2. Geweke (1992) on what is left: the first 10% against the last 50%, each mean's error from
     its own integrated autocorrelation time. |z| >= 2 means U is still drifting.
  3. Length: at least max(--min-eq, --k-tau x tau_U) moves past the plateau. --min-eq is the
     floor of 1000 moves asked for on 2026-11-29; --k-tau 20 is what makes the window hold
     about 20 independent samples, because tau_U is 400-3000 moves at these temperatures and
     1000 moves alone would be one or two independent samples, not a distribution.

WHY TWO STARTS AT SOME TEMPERATURES. A single-chain test cannot tell a plateau in a metastable
basin from equilibrium, and the 30000-move chains of 2026-11-12 show it bites here: at every T
from 16 to 316 the reference-started chain passes tests 1 and 3 by move ~3000, while the
random-started chain at the same T sits 23000-41000 higher in U and never meets it. Where the
two starts converge the equilibrium is certain; where they stay apart, the reference branch is
an UPPER bound on how folded the equilibrium is. --random chooses where the random-started
partner runs: none, hot (T >= 64, where its acceptance is 0.08-0.59 and it can actually relax;
at T = 16 and 32 it is 0.007 and 0.015, a frozen glass that would only burn GPU), or all.

Chain layout: the four temperatures already run on 2026-11-12 (T = 16, 32, 64, 128, 316) are
RESUMED in place in pten1d5r_study/equil/, the new ones go to pten1d5r_study/hot/. In both,
chain0 is the reference start (seed 100) and chain1 the random start (seed 101), so every
random-started chain begins from the SAME random sequence, numpy seed 101, Hd 309. --resume
needs data.dat, pars.txt, generator.npy, log.pt, start.txt and >= 4 eprot/*.pt in the run
directory, all gitignored, so the existing chains can only be resumed on astaroth, where they ran.

Usage, on astaroth from softmax/monte_carlo:
    nohup python -u hot_sweep.py run --random hot > hot_sweep.log 2>&1 &
    python -u hot_sweep.py status
    python -u hot_sweep.py frames --per-chain 100 --out pten1d5r_study/hot/frames.tsv
    nohup python -u energy_vs_rmsd.py score --ref pten_1d5r --frames pten1d5r_study/hot/frames.tsv \\
        --out pten1d5r_study/hot/scores.csv > hot_score.log 2>&1 &
    python plot_sweep.py --scores energy_rmsd/scores.csv pten1d5r_study/hot/scores.csv
"""
import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np

MONTE_CARLO_DIR = os.path.dirname(os.path.abspath(__file__))
STUDY = "pten1d5r_study"

# T, directory. chain0 = reference start, seed 100; chain1 = random start, seed 101.
# The existing 30000-move chains of 2026-11-12 live in equil/ and are resumed there.
SWEEP = [
	("16", f"{STUDY}/equil/T16"),
	("24", f"{STUDY}/hot/T24"),
	("32", f"{STUDY}/equil/T32"),
	("48", f"{STUDY}/hot/T48"),
	("64", f"{STUDY}/equil/T64"),
	("96", f"{STUDY}/hot/T96"),
	("128", f"{STUDY}/equil/T128"),
	("192", f"{STUDY}/hot/T192"),
	("316", f"{STUDY}/equil/T316"),
	("500", f"{STUDY}/hot/T500"),
	# 700 added 2026-12-01: the decode puts the unfolding between 500 (TM 0.63) and
	# 1000 (TM 0.25), and T = 1000 is also the only temperature where the two starts come
	# within 12 s.e. of each other. One point in the gap says whether that is one
	# transition or two separate things.
	("700", f"{STUDY}/hot/T700"),
	("1000", f"{STUDY}/hot/T1000"),
]
STARTS = {0: ("reference", 100), 1: ("random", 101)}
RANDOM_FROM_T = 64          # --random hot


def chains(random_policy):
	"""(label, T, run dir, start, seed) of every chain the policy asks for, coldest first."""
	out = []
	for T, base in SWEEP:
		for c, (start, seed) in STARTS.items():
			if c == 1 and (random_policy == "none" or (random_policy == "hot" and float(T) < RANDOM_FROM_T)):
				continue
			out.append((f"T{T}." + ("ref" if c == 0 else "rnd"), T, os.path.join(MONTE_CARLO_DIR, base,
				f"chain{c}"), start, seed))
	return out


# ----------------------------------------------------------------------------- plateau test

def load_U(run):
	"""move, U, Hd and accepted of a run's data.dat(.gz), or None if it has none yet."""
	from analyze_nsites import data_file, read_data
	path = data_file(run)
	if path is None:
		return None
	d = read_data(path)
	return d["move"], d["U"], d["Hd"].astype(float), d["acc"]


def mser(x, batch=100):
	"""MSER truncation point (in samples) and the largest point searched. The statistic for a cut
	at batch d is the variance of the remaining batch means over their count squared, i.e. the
	squared standard error of the mean of what is kept; the cut minimising it is where the
	transient ends. Searched over the first half only, as usual, since the statistic is
	unreliable when little data is left."""
	n = len(x) // batch
	if n < 4:
		return 0, 0
	y = np.asarray(x[:n * batch], float).reshape(n, batch).mean(1)
	best, d_best = math.inf, 0
	for d in range(0, n // 2 + 1):
		r = y[d:]
		v = ((r - r.mean()) ** 2).sum() / len(r) ** 2
		if v < best:
			best, d_best = v, d
	return d_best * batch, (n // 2) * batch


def geweke(x, first=0.1, last=0.5):
	"""Geweke z: mean of the first 10% against the mean of the last 50%, each mean's variance
	from its own integrated autocorrelation time."""
	from energy_vs_rmsd import tau_int
	x = np.asarray(x, float)
	a, b = x[:max(2, int(first * len(x)))], x[int((1 - last) * len(x)):]
	va = a.var() * max(1.0, tau_int(a)) / len(a)
	vb = b.var() * max(1.0, tau_int(b)) / len(b)
	return float((a.mean() - b.mean()) / math.sqrt(va + vb)) if va + vb > 0 else 0.0


def plateau(run, min_eq=1000, k_tau=20.0, batch=100):
	"""The single-chain equilibrium verdict for one run, as a dict (None if no data yet)."""
	from energy_vs_rmsd import tau_int
	got = load_U(run)
	if got is None:
		return None
	m, U, Hd, acc = got
	n = len(U)
	d, d_max = mser(U, batch)
	post = U[d:]
	tau = tau_int(post) if len(post) > 10 else float("nan")
	tau = tau if np.isfinite(tau) else float(len(post))
	z = geweke(post) if len(post) > 50 else float("nan")
	need = int(max(min_eq, k_tau * tau))
	pinned = d >= d_max and d_max > 0
	ok = (not pinned) and abs(z) < 2 and len(post) >= need
	why = []
	if pinned:
		why.append("plateau not found (cut pinned at half the chain)")
	if not abs(z) < 2:
		why.append(f"U still drifting (Geweke z {z:+.1f})")
	if len(post) < need:
		why.append(f"{len(post)} moves past the plateau, {need} wanted")
	return {"moves": int(m[-1]), "plateau_at": int(m[d]) if d < n else int(m[-1]), "post": len(post),
		"tau_U": tau, "N_eff": len(post) / tau, "z": z, "need": need, "ok": ok, "why": "; ".join(why),
		"U": float(post.mean()), "U_sd": float(post.std()), "U_se": float(post.std() * math.sqrt(tau / len(post))),
		"Hd": float(Hd[d:].mean()), "Hd_sd": float(Hd[d:].std()), "acc": float(acc[d:].mean())}


def extra_moves(p, seg, log_step=500):
	"""How far to take a chain next: the estimated shortfall, at least one segment's worth when the
	plateau itself is not established yet, rounded up to a --log-step multiple."""
	shortfall = p["need"] - p["post"]
	if p["why"].startswith("plateau not found"):
		step = seg
	elif "drifting" in p["why"]:
		step = max(seg, shortfall)
	else:
		step = max(shortfall, log_step)
	return int(math.ceil(step / log_step) * log_step)


def cmd_status(args):
	rows = []
	print(f"{'chain':10s} {'moves':>7s} {'plateau':>8s} {'past it':>8s} {'tau_U':>6s} {'N_eff':>6s} "
		f"{'Geweke':>7s} {'<U>':>9s} {'s.e.':>6s} {'<Hd>':>6s} {'acc':>6s}  verdict")
	for label, T, run, start, seed in chains("all"):
		p = plateau(run, args.min_eq, args.k_tau)
		if p is None:
			print(f"{label:10s} (not run yet)")
			continue
		rows.append((label, T, p))
		print(f"{label:10s} {p['moves']:7d} {p['plateau_at']:8d} {p['post']:8d} {p['tau_U']:6.0f} {p['N_eff']:6.1f} "
			f"{p['z']:+7.2f} {p['U']:9.0f} {p['U_se']:6.0f} {p['Hd']:6.1f} {p['acc']:6.3f}  "
			+ ("EQUILIBRATED" if p["ok"] else p["why"]))
	print("\nThe two starts at each T: where both exist, do they agree? |gap| / s.e. below 3 means they do.")
	by_T = {}
	for label, T, p in rows:
		by_T.setdefault(T, {})[label.split(".")[1]] = p
	for T, b in by_T.items():
		if "ref" in b and "rnd" in b:
			gap = b["rnd"]["U"] - b["ref"]["U"]
			se = math.hypot(b["ref"]["U_se"], b["rnd"]["U_se"])
			print(f"  T={T:>5s}  <U> reference start {b['ref']['U']:8.0f}  random start {b['rnd']['U']:8.0f}  "
				f"gap {gap:+8.0f} = {gap / se:+6.1f} s.e.  " + ("AGREE" if abs(gap / se) < 3 else "APART"))


def cmd_frames(args):
	"""Frames for energy_vs_rmsd.py score, evenly spaced over the WHOLE of every sweep chain that
	exists (burn-in 0), so the decoded structure can be followed against time from the start;
	plot_sweep.py keeps only those past each chain's plateau for its equilibrium statistics."""
	import energy_vs_rmsd
	runs = [f"{label}={run}" for label, T, run, start, seed in chains("all") if load_U(run) is not None]
	print(f"{len(runs)} chains: " + " ".join(r.split("=")[0] for r in runs), flush=True)
	energy_vs_rmsd.cmd_frames(argparse.Namespace(ref="pten_1d5r", runs=runs, burn_in_frac=0.0,
		per_chain=args.per_chain, out=args.out))


# ----------------------------------------------------------------------------- run (GPU)

def launch(run, T, start, seed, moves, resume, log_dir):
	cmd = [sys.executable, "-u", os.path.join(MONTE_CARLO_DIR, "run_nsites.py"), "--ref", "pten_1d5r",
		"--T", T, "--moves", str(moves), "--seed", str(seed), "--grad-mode", "one_pass",
		"--log-step", "500", "--print-step", "5000", "--out", run]
	cmd += ["--resume"] if resume else ["--start", start]
	log = os.path.join(log_dir, f"{os.path.basename(os.path.dirname(run))}_{os.path.basename(run)}.log")
	print(f"  launch {' '.join(cmd[2:])}  > {log}", flush=True)
	return subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT, cwd=MONTE_CARLO_DIR)


def restartable(run):
	import glob
	missing = [f for f in ("data.dat", "pars.txt", "generator.npy", "log.pt", "start.txt")
		if not os.path.isfile(os.path.join(run, f))]
	n = len(glob.glob(os.path.join(run, "eprot", "*.pt")))
	return missing, n


def cmd_run(args):
	todo = chains(args.random)
	if args.only:
		want = set(args.only)
		todo = [c for c in todo if c[0] in want]
		unknown = want - {c[0] for c in chains("all")}
		if unknown:
			raise SystemExit(f"FATAL: --only names chains that do not exist: {sorted(unknown)}")
		if not todo:
			raise SystemExit("FATAL: --only selected no chain; check --random too.")
	if args.skip:
		todo = [c for c in todo if c[0] not in set(args.skip)]
	print(f"== {time.strftime('%c')}  {len(todo)} chains, --random {args.random}, segments of {args.seg}, "
		f"cap {args.max_moves} moves, test: plateau + max({args.min_eq}, {args.k_tau:g} tau_U) moves past it",
		flush=True)
	try:
		free = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
			"--format=csv,noheader,nounits"]).decode().split()[0])
	except Exception:
		free = None
	if free is not None and free < 11000:
		raise SystemExit(f"FATAL: {free} MiB free on the GPU; two PTEN chains need ~11000. Check nvidia-smi.")

	# Fail before anything starts: an existing run directory must be restartable, or the
	# sampler would clear it and start over.
	state = {}
	for label, T, run, start, seed in todo:
		if os.path.isdir(run) and os.path.isfile(os.path.join(run, "pars.txt")):
			missing, n = restartable(run)
			if missing or n < 4:
				raise SystemExit(f"FATAL: {run} exists but cannot be resumed (missing {missing}, {n} eprot "
					"files). It was run elsewhere, or its files were cleaned. Nothing started.")
			state[label] = "resume"
		else:
			state[label] = "new"
		print(f"  {label:10s} {state[label]:6s} {os.path.relpath(run, MONTE_CARLO_DIR)}", flush=True)

	log_dir = os.path.join(MONTE_CARLO_DIR, f"{STUDY}/hot/logs")
	os.makedirs(log_dir, exist_ok=True)
	done, rnd = set(), 0
	while len(done) < len(todo):
		rnd += 1
		# This round's work: every unfinished chain, with the length it should reach next.
		work = []
		for label, T, run, start, seed in todo:
			if label in done:
				continue
			if state[label] == "new":
				work.append((label, T, run, start, seed, args.init, False))
				continue
			p = plateau(run, args.min_eq, args.k_tau)
			if p["ok"]:
				print(f"  {label:10s} EQUILIBRATED at {p['moves']} moves: plateau from {p['plateau_at']}, "
					f"{p['post']} moves past it = {p['N_eff']:.0f} tau_U, <U> {p['U']:.0f} +- {p['U_se']:.0f}", flush=True)
				done.add(label)
				continue
			if p["moves"] >= args.max_moves:
				print(f"  {label:10s} STOPPED at the cap of {args.max_moves} moves, not equilibrated: {p['why']}",
					flush=True)
				done.add(label)
				continue
			nxt = min(args.max_moves, p["moves"] + extra_moves(p, args.seg))
			print(f"  {label:10s} at {p['moves']} -> {nxt}: {p['why']}", flush=True)
			work.append((label, T, run, start, seed, nxt, True))
		if not work:
			break
		print(f"== round {rnd}, {time.strftime('%c')}: {len(work)} chains to run, two at a time", flush=True)
		for i in range(0, len(work), 2):
			procs = []
			for label, T, run, start, seed, moves, resume in work[i:i + 2]:
				os.makedirs(run, exist_ok=True)
				procs.append((label, run, launch(run, T, start, seed, moves, resume, log_dir)))
			for label, run, pr in procs:
				rc = pr.wait()
				if rc != 0:
					raise SystemExit(f"FATAL: {label} exited with {rc}; see its log in {log_dir}. Stopping.")
				subprocess.run(["gzip", "-kf", os.path.join(run, "data.dat")], check=False)
				state[label] = "resume"
			print(f"   pair done {time.strftime('%c')}", flush=True)

	print(f"\n== sweep finished {time.strftime('%c')}\n", flush=True)
	cmd_status(args)


def main():
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)
	for name in ("run", "status"):
		s = sub.add_parser(name)
		s.add_argument("--min-eq", type=int, default=1000, help="moves past the plateau, at least")
		s.add_argument("--k-tau", type=float, default=20.0, help="... and at least this many tau_U")
	r = sub.choices["run"]
	r.add_argument("--random", choices=["none", "hot", "all"], default="hot",
		help=f"where the random-started partner runs: none, T >= {RANDOM_FROM_T}, or every T")
	r.add_argument("--init", type=int, default=30000, help="first segment of a new chain")
	r.add_argument("--seg", type=int, default=20000, help="the least a chain is extended by")
	r.add_argument("--max-moves", type=int, default=150000, help="cap per chain")
	r.add_argument("--only", nargs="+", metavar="LABEL",
		help="run only these chains, by label (T64.ref T96.rnd ...); everything else is left alone")
	r.add_argument("--skip", nargs="+", metavar="LABEL",
		help="run everything except these, e.g. the frozen random chains T16.rnd T32.rnd")
	f = sub.add_parser("frames", help="whole-chain frames of every sweep chain, for energy_vs_rmsd.py score")
	f.add_argument("--per-chain", type=int, default=100)
	f.add_argument("--out", default=os.path.join(MONTE_CARLO_DIR, STUDY, "hot", "frames.tsv"))
	a = ap.parse_args()
	sys.path.insert(0, MONTE_CARLO_DIR)
	for p in ("../code", "../code/tests", "../../customs"):
		sys.path.insert(1, os.path.abspath(os.path.join(MONTE_CARLO_DIR, p)))
	{"run": cmd_run, "status": cmd_status, "frames": cmd_frames}[a.cmd](a)


if __name__ == "__main__":
	main()
