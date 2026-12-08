#!/usr/bin/env python
"""Write the accepted-rows-only form of a run's trajectory file.

WHY: data.dat holds one row per PROPOSED move, and 95-99% of the proposals
are rejected (acceptance is 0.050 at T=2, 0.010 at T=1). A rejected row
repeats the current U and Hd_to_ref unchanged, so the whole per-move series
of U, Hd and acceptance is recoverable from the accepted rows alone plus the
total number of moves. At 10^6 moves a chain's data.dat.gz is 59 MB -- past
GitHub's 50 MB warning, and gzip does not delta-compress, so every resume
pushes a whole new blob and .git grows by another ~50 MB. The accepted-rows
file is 1-5% of the rows.

WHAT IS KEPT: the header comment block, the column header, move 0, every row
with accepted == 1, and the last row of the file (which carries the final
`time`, `acc_moves` and `acc_rate`). Two marker comments are added:

    # compact: accepted-rows-only
    # total_moves: <N>

WHAT IS LOST: the per-move dU / log_a_AB / log_a_BA / log_ratio and the
site/cur_aa/proposed_aa of the REJECTED proposals, and the per-move `time`
column. Nothing analyze_nsites.py, hot_sweep.py, plot_sweep.py,
pten_k_sites.py or energy_vs_rmsd.py computes uses any of those: U, Hd,
acceptance and the reconstructed sequences all come out bit-identical
(`--verify` proves it on a given run). The tools that DO read the rejected
rows -- summarize_sweep.py's mean_dU over all moves, and plot_run.py's dU /
log_ratio panels -- run on the machine that produced the chain, where the
full data.dat is still there and still wins in analyze_nsites.data_file().

USAGE
    python compact_data.py <run dir> [<run dir> ...]        # write data_acc.dat.gz
    python compact_data.py --verify <run dir> [...]         # check, write nothing
    python compact_data.py --all pten1d5r_study             # every chain under a tree

A run directory is one holding data.dat or data.dat.gz (e.g.
pten1d5r_study/equil_ref/T2/chain0).
"""

import argparse
import glob
import gzip
import os
import sys

import numpy as np

MARKER = "# compact: accepted-rows-only"


def _open(path, mode="rt"):
	return gzip.open(path, mode) if path.endswith(".gz") else open(path, mode)


def full_file(run):
	"""The uncompacted trajectory file of a run, or None."""
	for name in ("data.dat", "data.dat.gz"):
		if os.path.isfile(f"{run}/{name}"):
			return f"{run}/{name}"
	return None


def compact(src, dst):
	"""Write the accepted-rows-only form of src to dst. Returns (kept, total)."""
	head, keys, kept, last, n_moves = [], None, [], None, 0
	with _open(src) as f, gzip.open(dst + ".tmp", "wt") as g:
		for line in f:
			if keys is None:
				if line.startswith("#") or not line.strip():
					head.append(line)
					continue
				keys = line.rstrip("\n").split("\t")
				i_move, i_acc = keys.index("move"), keys.index("accepted")
				g.writelines(head)
				g.write(f"{MARKER}\n")
				g.write("# total_moves: PLACEHOLDER\n")  # rewritten below
				g.write(line)
				continue
			if not line.strip():
				continue
			parts = line.rstrip("\n").split("\t")
			move = int(parts[i_move])
			n_moves = max(n_moves, move)
			if move == 0 or parts[i_acc] == "1":
				g.write(line)
				kept.append(move)
			last = line
		if last is not None and (not kept or kept[-1] != n_moves):
			g.write(last)
	# the total is only known at the end, so patch the placeholder in one pass
	with gzip.open(dst + ".tmp", "rt") as f, gzip.open(dst, "wt") as g:
		for line in f:
			g.write(f"# total_moves: {n_moves}\n" if line.startswith("# total_moves:") else line)
	os.remove(dst + ".tmp")
	return len(kept), n_moves


def verify(run):
	"""Compare every series read_data() returns, and what analyze_nsites
	derives from them, between the full file and the compact one."""
	from analyze_nsites import read_data, read_start, reconstruct, tau_int
	from hot_sweep import mser

	src, dst = full_file(run), f"{run}/data_acc.dat.gz"
	if src is None or not os.path.isfile(dst):
		print(f"{run}: need both {src} and {dst}")
		return False
	a, b = read_data(src), read_data(dst)
	ok = True
	for k in ("move", "U", "Hd", "acc"):
		same = len(a[k]) == len(b[k]) and bool(np.all(np.asarray(a[k]) == np.asarray(b[k])))
		print(f"  {k:6s} {'identical' if same else 'DIFFERS'}  (n={len(a[k])})")
		ok &= same
	# the quantities the equilibrium tests actually quote, and the replayed
	# sequences themselves
	start, got = read_start(run), {}
	for name, d in (("full", a), ("compact", b)):
		cut, _ = mser(d["U"])
		tau, closed = tau_int(d["U"][cut:])
		snaps, smoves, bad = reconstruct(d, start, max(1, len(d["move"]) // 50), None)
		print(f"  {name:8s} mser={cut} tau_U={tau:.1f}{'' if closed else '+'} "
			f"<U>={d['U'][cut:].mean():.6f} <Hd>={d['Hd'][cut:].mean():.6f} "
			f"acc={d['acc'].mean():.6f} snaps={snaps.shape} bad={bad}")
		got[name] = (snaps, smoves)
	same = (bool(np.array_equal(got["full"][0], got["compact"][0]))
		and bool(np.array_equal(got["full"][1], got["compact"][1])))
	print(f"  replayed sequences {'identical' if same else 'DIFFER'}")
	return ok and same


def main():
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("runs", nargs="+", help="run directories, or a tree with --all")
	p.add_argument("--all", action="store_true", help="treat each argument as a tree and find every run under it")
	p.add_argument("--verify", action="store_true", help="compare the compact file with the full one; write nothing")
	p.add_argument("--force", action="store_true", help="rewrite a data_acc.dat.gz that is newer than the source")
	a = p.parse_args()

	runs = []
	for r in a.runs:
		if a.all:
			runs += sorted({os.path.dirname(f) for pat in ("data.dat", "data.dat.gz")
				for f in glob.glob(f"{r}/**/{pat}", recursive=True)})
		else:
			runs.append(r.rstrip("/"))
	if not runs:
		sys.exit("no run directory with a data.dat or data.dat.gz found")

	bad = 0
	for run in runs:
		if a.verify:
			print(run)
			bad += not verify(run)
			continue
		src = full_file(run)
		if src is None:
			print(f"{run}: no data.dat or data.dat.gz, skipped")
			continue
		dst = f"{run}/data_acc.dat.gz"
		if os.path.isfile(dst) and not a.force and os.path.getmtime(dst) >= os.path.getmtime(src):
			print(f"{run}: data_acc.dat.gz is up to date")
			continue
		kept, n = compact(src, dst)
		s_in, s_out = os.path.getsize(src), os.path.getsize(dst)
		print(f"{run}: {kept} kept of {n} moves ({100 * kept / max(n, 1):.2f}%)  "
			f"{s_in / 1e6:.1f} MB -> {s_out / 1e6:.1f} MB from {os.path.basename(src)}")
	sys.exit(1 if bad else 0)


if __name__ == "__main__":
	main()
