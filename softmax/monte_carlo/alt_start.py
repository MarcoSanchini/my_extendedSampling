#!/usr/bin/env python
"""A second starting sequence for the low- and mid-temperature equilibrium test.

WHY. At T >= 64 the second chain starts from a uniform random sequence, and where the two
starts meet, equilibrium is proved rather than assumed. At low T that control is useless: a
random sequence at T = 1-8 is a frozen glass (acceptance 0.004-0.06 at T = 16-64 already),
so it would never reach the reference branch inside any budget we have.

The substitute asked for by the supervisor (2026-11-30): start the second chain from a
NATURAL sequence that is far from the reference in Hamming distance but folds to the same
structure. It sits on the folded branch, so it can move; it is far away, so it still tests
whether the chain's statistics depend on where it started. Convergence of the two then means
the same thing a random start would have meant at high T.

WHAT THIS DOES.

  mine    Reads the PTEN alignments already in the repo (a3m files keyed on the 1D5R query,
          so every hit is already aligned to the 324 reference columns), keeps the hits that
          cover all 324 columns, ranks them by Hamming distance to the reference, and writes
          them in the `energy_vs_rmsd.py frames` format so `score` folds them with no new
          GPU code. CPU only.

  report  Reads the scores back, prints the candidates with their fold quality beside their
          distance, and writes the chosen one as a one-line .txt that
          `run_nsites.py --start <that file>` consumes directly.

A candidate may be missing a handful of the 324 columns (a short gap where the homologue
deletes a loop residue). Those columns are filled with the REFERENCE residue, which is the
only choice that keeps the length fixed at 324, and the count is reported per candidate:
a sequence needing more than --max-patch of them is dropped rather than rebuilt.
"""

import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "../code/tests"))

AA = "ACDEFGHIKLMNPQRSTVWY"
FRAME_COLS = ["frame_id", "label", "T", "chain", "move", "U", "Hd", "tau_U", "spacing", "seq"]
SOURCES = [
	"pten_natural/msa_sources/uniref100_aligned.a3m",
	"pten_natural/raw/1d5r_A_uniref90_hits.a3m",
]


def read_a3m(path):
	"""(name, sequence) pairs. The first is the query."""
	out, name, buf = [], None, []
	for line in open(path):
		line = line.rstrip()
		if line.startswith(">"):
			if name is not None:
				out.append((name, "".join(buf)))
			name, buf = line[1:], []
		elif line:
			buf.append(line)
	if name is not None:
		out.append((name, "".join(buf)))
	return out


def match_columns(seq):
	"""The query columns of an a3m row: upper case and gaps, insertions dropped."""
	return "".join(c for c in seq if not c.islower()).upper()


def organism(header):
	"""Tax=... from a UniRef header, or the accession if it has none."""
	if "Tax=" in header:
		return header.split("Tax=")[1].split(" TaxID=")[0].strip()
	return header.split()[0]


def cmd_mine(args):
	from references import get_reference
	_, ref = get_reference(args.ref)
	L = len(ref)
	cands = {}
	for rel in args.sources:
		path = rel if os.path.isabs(rel) else os.path.join(HERE, rel)
		if not os.path.exists(path):
			print(f"missing, skipped: {path}")
			continue
		rows = read_a3m(path)
		if match_columns(rows[0][1]) != ref:
			print(f"skipped {os.path.basename(path)}: its query is not --ref {args.ref}")
			continue
		kept = 0
		for name, raw in rows[1:]:
			col = match_columns(raw)
			if len(col) != L:
				continue
			patch = sum(1 for c in col if c not in AA)
			if patch > args.max_patch:
				continue
			seq = "".join(c if c in AA else r for c, r in zip(col, ref))
			hd = sum(a != b for a, b in zip(seq, ref))
			kept += 1
			old = cands.get(seq)
			if old is None or patch < old["patch"]:
				cands[seq] = {"hd": hd, "patch": patch, "acc": name.split()[0],
					"org": organism(name), "src": os.path.basename(path)}
		print(f"{os.path.basename(path):30s} {len(rows) - 1:6d} hits, {kept:5d} cover all {L} columns")

	ranked = sorted(cands.items(), key=lambda kv: -kv[1]["hd"])
	if not ranked:
		raise SystemExit("no candidate covers the whole reference; raise --max-patch")

	# The most distant ones, then one per lower Hamming band as a fall-back if the far ones
	# turn out not to fold. One sequence per organism, so the shortlist is not ten moths.
	picked, seen_org = [], set()
	for seq, m in ranked:
		if len(picked) >= args.top:
			break
		if m["org"] in seen_org:
			continue
		seen_org.add(m["org"])
		picked.append((seq, m))
	for lo in args.bands:
		band = [(s, m) for s, m in ranked if lo <= m["hd"] < lo + args.band_width
			and m["org"] not in seen_org]
		if band:
			seq, m = band[0]
			seen_org.add(m["org"])
			picked.append((seq, m))
	picked.sort(key=lambda sm: -sm[1]["hd"])

	out = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	with open(out, "w", newline="") as f:
		w = csv.writer(f, delimiter="\t")
		w.writerow(FRAME_COLS)
		# No reference row: `score` writes its own, and two would be scored twice. U is left
		# empty on purpose -- these sequences come from an alignment, not from a chain, so
		# there is no logged energy; `score` then fills U_am from its own recomputation,
		# which is why the command below asks it to recheck every frame.
		for i, (seq, m) in enumerate(picked):
			w.writerow([m["acc"], "homolog", 0, "", i + 1, "", m["hd"], "", "", seq])
	meta = os.path.splitext(out)[0] + "_meta.tsv"
	with open(meta, "w", newline="") as f:
		w = csv.writer(f, delimiter="\t")
		w.writerow(["accession", "organism", "Hd", "patched", "source"])
		for seq, m in picked:
			w.writerow([m["acc"], m["org"], m["hd"], m["patch"], m["src"]])

	print(f"\n{len(cands)} distinct full-coverage homologues, Hd {ranked[-1][1]['hd']}-{ranked[0][1]['hd']}.")
	print(f"Shortlisted {len(picked)} -> {out} (and {os.path.basename(meta)})")
	print(f"{'accession':24s} {'Hd':>4s} {'%':>5s} {'patched':>7s}  organism")
	for seq, m in picked:
		print(f"{m['acc']:24s} {m['hd']:>4d} {100 * m['hd'] / L:>4.0f}% {m['patch']:>7d}  {m['org']}")
	rel_out = os.path.relpath(out, HERE)
	print(f"\nNext, on the GPU:\n  nohup python -u energy_vs_rmsd.py score --ref {args.ref} "
		f"--frames {rel_out} \\\n      --out {os.path.splitext(rel_out)[0]}_scores.csv --noise-frames 0 "
		f"--recheck-am {len(picked)} > alt_start_score.log 2>&1 &")


def cmd_report(args):
	import pandas as pd
	from references import get_reference
	_, ref = get_reference(args.ref)
	scores = args.scores if os.path.isabs(args.scores) else os.path.join(HERE, args.scores)
	d = pd.read_csv(scores)
	frames = pd.read_csv(args.frames if os.path.isabs(args.frames) else os.path.join(HERE, args.frames),
		sep="\t", dtype={"T": str})
	seqs = dict(zip(frames.frame_id, frames.seq))
	meta_path = os.path.splitext(args.frames)[0] + "_meta.tsv"
	meta_path = meta_path if os.path.isabs(meta_path) else os.path.join(HERE, meta_path)
	org = {}
	if os.path.exists(meta_path):
		m = pd.read_csv(meta_path, sep="\t")
		org = dict(zip(m.accession, m.organism))

	# U_am comes from U_am_calc here: these sequences have no logged energy of their own,
	# so `score` recomputes it, for as many frames as --recheck-am allowed.
	if "U_am_calc" in d.columns:
		d["U_am"] = d.U_am_calc.where(d.U_am_calc.notna(), d.U_am)
	cols = ["Hd", "rmsd_xtal", "tm_xtal", "plddt", "rg_ca", "U_am"]
	cols = [c for c in cols if c in d.columns]
	ref_row = d[d.frame_id == "reference"]
	print("# The reference's own decode is the yardstick. A candidate folds if its RMSD and "
		"TM-score\n# are near it and far from an unfolded sequence (about 20 A, TM 0.17).")
	print(f"{'accession':24s} " + " ".join(f"{c:>9s}" for c in cols) + "  organism")
	if len(ref_row):
		r = ref_row.iloc[0]
		print(f"{'reference':24s} " + " ".join(f"{r[c]:>9.3f}" for c in cols) + "  Homo sapiens")
	cand = d[d.frame_id != "reference"].sort_values("Hd", ascending=False)
	for _, r in cand.iterrows():
		print(f"{r.frame_id:24s} " + " ".join(f"{r[c]:>9.3f}" for c in cols)
			+ f"  {org.get(r.frame_id, '')}")

	ok = cand[(cand.tm_xtal >= args.min_tm) & (cand.rmsd_xtal <= args.max_rmsd)]
	if not len(ok):
		print(f"\nNone passes TM >= {args.min_tm} and RMSD <= {args.max_rmsd}. Loosen the cut, "
			"or mine further down the Hamming ranking.")
		return
	if args.near_hd is not None:
		# A COLD temperature does not want the farthest start. Overdispersion only has to beat
		# the ensemble's own spread, and the cold ensembles are narrow (at T=1 the sampled
		# sequences reach Hd 28 from the reference at most, at T=1.5 they reach 59), while the
		# cost of the descent is linear in the distance: measured on the T=2 chain, about 79
		# ACCEPTED moves per unit of Hd closed, which at acceptance 0.010 is 7700 moves per
		# unit. So at T <= 1.5 a start a little outside the ensemble is the same test for a
		# fifth of the time, and this picks the folding candidate nearest a target distance.
		best = ok.iloc[(ok.Hd - args.near_hd).abs().values.argsort()[0]]
		how = f"Closest candidate to Hd {args.near_hd} that folds"
	else:
		best = ok.iloc[0]
		how = "Farthest candidate that still folds"
	print(f"\n{how}: {best.frame_id} ({org.get(best.frame_id, '')}), "
		f"Hd {best.Hd:.0f} of {len(ref)} = {100 * best.Hd / len(ref):.0f}%, "
		f"RMSD {best.rmsd_xtal:.2f} A, TM {best.tm_xtal:.2f}, pLDDT {best.plddt:.0f}, "
		f"U_am {best.U_am:.0f}")
	out = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	with open(out, "w") as f:
		f.write(f"# {best.frame_id} {org.get(best.frame_id, '')}: Hd {best.Hd:.0f} to pten_1d5r, "
			f"RMSD {best.rmsd_xtal:.2f} A, TM {best.tm_xtal:.2f}, pLDDT {best.plddt:.0f}\n")
		f.write(seqs[best.frame_id] + "\n")
	print(f"Wrote {out}\nUse it with:  run_nsites.py --ref {args.ref} --start {os.path.relpath(out, HERE)} ...")


def main():
	ap = argparse.ArgumentParser(description=__doc__,
		formatter_class=argparse.RawDescriptionHelpFormatter)
	sub = ap.add_subparsers(dest="cmd", required=True)

	m = sub.add_parser("mine", help="shortlist distant homologues from the repo's alignments (CPU)")
	m.add_argument("--ref", default="pten_1d5r")
	m.add_argument("--sources", nargs="+", default=SOURCES)
	m.add_argument("--max-patch", type=int, default=6,
		help="columns a candidate may be missing, filled with the reference residue")
	m.add_argument("--top", type=int, default=8, help="most distant candidates, one per organism")
	m.add_argument("--bands", type=int, nargs="*", default=[100, 125, 150],
		help="also take one candidate starting at each of these Hamming distances")
	m.add_argument("--band-width", type=int, default=10)
	m.add_argument("--out", default="pten1d5r_study/alt_start/candidates.tsv")
	m.set_defaults(func=cmd_mine)

	r = sub.add_parser("report", help="read the scores back and write the chosen start (CPU)")
	r.add_argument("--ref", default="pten_1d5r")
	r.add_argument("--frames", default="pten1d5r_study/alt_start/candidates.tsv")
	r.add_argument("--scores", default="pten1d5r_study/alt_start/candidates_scores.csv")
	r.add_argument("--min-tm", type=float, default=0.7)
	r.add_argument("--max-rmsd", type=float, default=4.0)
	r.add_argument("--near-hd", type=int, default=None,
		help="pick the folding candidate NEAREST this Hamming distance instead of the farthest; "
			"for a cold chain, where the farthest start cannot arrive in affordable time")
	r.add_argument("--out", default="pten1d5r_study/alt_start/start_homolog.txt")
	r.set_defaults(func=cmd_report)

	args = ap.parse_args()
	args.func(args)


if __name__ == "__main__":
	main()
