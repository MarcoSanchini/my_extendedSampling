"""
More natural PTEN homologues for the landscape figure, spread over Hamming distance and not
repeating any sequence already scored.

  cd softmax/monte_carlo
  python -u mine_naturals.py --want 30 --exclude energy_rmsd/natural_frames.tsv \
      --out energy_rmsd/natural2_frames.tsv

Reuses alt_start.py's reader: a hit counts only if it covers all 324 reference columns with at
most --max-patch non-canonical characters (those are filled from the reference). One sequence
per organism per band, the most distant first, so a band is not ten strains of one moth.

The family's own distribution is bimodal -- vertebrate orthologs at Hd 10-50, invertebrate
ones at Hd 110-170, and almost nothing between (8 sequences in all of Hd 60-109 in
uniref100). A band with no candidates cannot be filled from this alignment; the script says so
rather than drifting into a neighbouring band.
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import alt_start as A  # noqa: E402
from energy_vs_rmsd import FRAME_COLS  # noqa: E402


def candidates(sources, ref, max_patch):
	L = len(ref)
	out = {}
	for rel in sources:
		path = rel if os.path.isabs(rel) else os.path.join(HERE, rel)
		if not os.path.exists(path):
			print(f"missing, skipped: {path}")
			continue
		rows = A.read_a3m(path)
		if A.match_columns(rows[0][1]) != ref:
			print(f"skipped {os.path.basename(path)}: its query is not the reference")
			continue
		for name, raw in rows[1:]:
			col = A.match_columns(raw)
			if len(col) != L:
				continue
			patch = sum(1 for c in col if c not in A.AA)
			if patch > max_patch:
				continue
			seq = "".join(c if c in A.AA else r for c, r in zip(col, ref))
			m = out.get(seq)
			if m is None or patch < m["patch"]:
				out[seq] = {"hd": sum(a != b for a, b in zip(seq, ref)), "patch": patch,
					"acc": name.split()[0], "org": A.organism(name), "src": os.path.basename(path)}
	return out


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--ref", default="pten_1d5r")
	ap.add_argument("--sources", nargs="+", default=A.SOURCES)
	ap.add_argument("--max-patch", type=int, default=6)
	ap.add_argument("--width", type=int, default=10, help="Hamming band width")
	ap.add_argument("--want", type=int, default=30, help="how many new homologues in total")
	ap.add_argument("--exclude", nargs="*", default=[], help="frame files whose sequences are already scored")
	ap.add_argument("--max-per-organism", type=int, default=1,
		help="per Hamming band. 0 = no limit, which takes every strain and isoform of the same "
		"organism; those are distinct sequences but not independent observations")
	ap.add_argument("--label", default="nat2")
	ap.add_argument("--out", required=True)
	a = ap.parse_args()
	from references import get_reference
	_, ref = get_reference(a.ref)

	seen = set()
	for path in a.exclude:
		p = path if os.path.isabs(path) else os.path.join(HERE, path)
		with open(p) as f:
			r = csv.DictReader(f, delimiter="\t")
			seen |= {row["seq"] for row in r}
	cands = {s: m for s, m in candidates(a.sources, ref, a.max_patch).items() if s not in seen}
	print(f"{len(cands)} full-coverage homologues not already scored ({len(seen)} excluded)")

	bands = {}
	for s, m in cands.items():
		bands.setdefault(m["hd"] // a.width * a.width, []).append((s, m))
	for lo in sorted(bands):
		bands[lo].sort(key=lambda sm: (sm[1]["patch"], -sm[1]["hd"]))
	# Round-robin over the bands, one organism per band, so the new set is spread over Hd
	# rather than piling into the band the family happens to be densest in.
	picked, taken, n_org = [], set(), {lo: {} for lo in bands}
	cap = a.max_per_organism if a.max_per_organism > 0 else 10 ** 9
	while len(picked) < a.want:
		added = 0
		for lo in sorted(bands):
			if len(picked) >= a.want:
				break
			for s, m in bands[lo]:
				if s in taken or n_org[lo].get(m["org"], 0) >= cap:
					continue
				n_org[lo][m["org"]] = n_org[lo].get(m["org"], 0) + 1
				taken.add(s)
				picked.append((s, m))
				added += 1
				break
		if not added:
			print(f"nothing left to take under --max-per-organism {a.max_per_organism}: "
				f"{len(picked)} picked")
			break
	picked.sort(key=lambda sm: sm[1]["hd"])

	out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
	os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
	with open(out, "w", newline="") as f:
		w = csv.writer(f, delimiter="\t")
		w.writerow(FRAME_COLS)
		# No logged U: these come from an alignment, not a chain, so `score` must recompute
		# U_am for every row (--recheck-am >= the number of frames).
		for i, (s, m) in enumerate(picked):
			w.writerow([f"{a.label}{m['hd']}_{i}", a.label, 0, "", i + 1, "", m["hd"], "", "", s])
	meta = os.path.splitext(out)[0] + "_meta.tsv"
	with open(meta, "w", newline="") as f:
		w = csv.writer(f, delimiter="\t")
		w.writerow(["accession", "organism", "Hd", "patched", "source"])
		for s, m in picked:
			w.writerow([m["acc"], m["org"], m["hd"], m["patch"], m["src"]])
	print(f"{len(picked)} new homologues -> {os.path.relpath(out, HERE)} (and {os.path.basename(meta)})")
	per = {}
	for _, m in picked:
		per[m["hd"] // a.width * a.width] = per.get(m["hd"] // a.width * a.width, 0) + 1
	print("per band: " + ", ".join(f"{lo}-{lo + a.width}: {n}" for lo, n in sorted(per.items())))
	print(f"\nNext, on the GPU:\n  nohup python -u energy_vs_rmsd.py score --ref {a.ref} "
		f"--frames {os.path.relpath(out, HERE)} \\\n      --out "
		f"{os.path.splitext(os.path.relpath(out, HERE))[0].replace('_frames', '')}_scores.csv "
		f"--recheck-am {len(picked)} > natural2_score.log 2>&1 &")


if __name__ == "__main__":
	main()
