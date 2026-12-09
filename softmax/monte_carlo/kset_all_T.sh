#!/usr/bin/env bash
# Every temperature of the ladder through `pten_variants.py profiles`, in both windows, and
# the two all-T tables concatenated.
#
#   bash kset_all_T.sh [OUT_DIR]        (default pten_variants)
#
# Why four runs and not one: the ladder is split across two directories (equil_ref holds
# T = 1, 1.5, 2, 4, 8, 16; T = 3, 5, 6 only ever ran in equil) and --runs-dir takes one, and
# each has to be done in BOTH windows:
#   burnin0.8     a statement about ONE temperature;
#   matched16000  anything COMPARING temperatures. A fixed burn-in fraction gives the hot
#                 chains the shortest windows, which attenuates their entropy and invented a
#                 maximum at T=6 (PR #69).
# Each pass needs the merged variant table beside it, so it is copied into every scratch dir.
set -eu
cd "$(dirname "$(readlink -f "$0")")"
OUT=${1:-pten_variants}
SRC=pten_variants
mkdir -p "$OUT"

run_one () {                                   # $1 dir, $2 temperatures, $3 window flag, $4 tag
	local d="$OUT/allT/$4"
	mkdir -p "$d"
	cp "$SRC/pten_variants_merged.tsv" "$d/" 2>/dev/null || true
	cp "$SRC/snv_reachability.tsv" "$d/" 2>/dev/null || true
	python -u pten_variants.py profiles --runs-dir "pten1d5r_study/$1" --temperatures $2 \
		$3 --out-dir "$d" > "$d/profiles.log" 2>&1
}

# Three K-set rules, because the report's table shows all three: the sigma rule in use, the
# stricter k=2, and the lowest-10% rule of the first version, which is the only one that is
# non-empty below T=4 (and only because the cut then falls inside the block of frozen sites).
for W in "burnin:--burn-in-frac 0.8" "matched:--match-accepted 16000"; do
	for R in "sigma1.5:--sampled-k-sigma 1.5" "sigma2:--sampled-k-sigma 2" \
			"frac0.1:--sampled-k-sigma none --sampled-k-frac 0.1"; do
		w=${W%%:*}; r=${R%%:*}
		run_one equil_ref "T1 T1.5 T2 T4 T8 T16" "${W#*:} ${R#*:}" "ref_${w}_${r}"
		run_one equil     "T3 T5 T6"             "${W#*:} ${R#*:}" "equil_${w}_${r}"
	done
done

python - "$OUT" <<'PY'
import os, sys, pandas as pd
out = sys.argv[1]
tags = {f"{d}_{w}_{r}": ({"burnin": "burnin0.8", "matched": "matched16000"}[w], f"equil{'_ref' if d == 'ref' else ''}", r)
	for d in ("ref", "equil") for w in ("burnin", "matched")
	for r in ("sigma1.5", "sigma2", "frac0.1")}
for name, rules in (("kset_enrichment", ("sigma1.5", "sigma2", "frac0.1")),
		("kset_density_correlations", ("sigma1.5",))):          # densities do not depend on the cut
	parts = []
	for tag, (window, runs, rule) in tags.items():
		if rule not in rules:
			continue
		p = os.path.join(out, "allT", tag, name + ".tsv")
		if not os.path.isfile(p):
			raise SystemExit(f"missing {p}")
		d = pd.read_csv(p, sep="\t")
		d.insert(0, "window", window)
		if name == "kset_enrichment":
			d.insert(1, "rule", rule)
		d["runs_dir"] = runs
		parts.append(d)
	dest = os.path.join(out, name + "_all_T.tsv")
	pd.concat(parts, ignore_index=True).to_csv(dest, sep="\t", index=False, float_format="%.4g")
	print("wrote", dest)
PY
