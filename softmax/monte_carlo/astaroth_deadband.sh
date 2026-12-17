#!/usr/bin/env bash
# Marco's DEADBAND as the sampling energy, 2026-12-17.
#
#   E = sum_{i<=j} [ (1/k) log(1 + exp(k (sqrt(d_ij^2 + eta^2) - eta - tau))) ]^2,
#   d_ij = log A_ij - log A^ref_ij
#
# WHY RUN IT, in Marco's words: the parameters of the r(U_am) fit are certainly specific to
# this sequence, whereas (tau, k, eta) are set by QUANTILES OF THE DEVIATION'S OWN
# DISTRIBUTION, so they can be recalibrated for another reference from one forward pass
# instead of a sweep and a fit. The plan is: reproduce the logrev sweep's ensembles with this
# energy, then recalibrate on one or two other sequences and see whether the result carries.
#
#   STOP THE RESUMED logrev CHAINS FIRST (Marco's call, 2026-12-17):
#     pkill -f astaroth_logrev.sh ; pkill -f "energy-map logrev" ; sleep 5 ; nvidia-smi
#   They are resumable, so nothing is lost; relaunch them later with the same command.
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo && git pull
#   nohup bash astaroth_deadband.sh > astaroth_deadband.log 2>&1 &
#   tail -f astaroth_deadband.log
#
#   PART 0  smoke test, ~2 min: 500 moves at T=4 that must not crash, with the energy and
#           pars.txt printed. STOPS the script if the launch dies.
#   PART A  production: two chains at each T, from the reference (seed 100) and from the
#           Drosophila homologue at Hd 175 (seed 300), PROD_MOVES each.
#
# TEMPERATURE: there is NO energy map here, so T is on the U_am scale directly, and the grid
# is four temperatures where the U_am ladder ALREADY has equilibrated chains, so the
# comparison is like for like. MEASURED on the 675-frame table, dU/dHd is 46.06 for the
# deadband against U_am's 46.08 on folded frames (72.4 vs 74.0 pooled) -- the two energies
# charge the SAME amount per substitution, so lambda = 1 and the U_am ladder's temperatures
# carry over with no rescaling. That is the one thing worth checking in the smoke test's
# acceptance: it should land near the U_am chain's at the same T.
#
# tau = 0 is deliberate: it is the point Marco judged promising, and it is the one that
# should REPRODUCE the U_am ensembles (the energy is U_am to a factor 1.03 on 675 frames,
# plus a constant 1121 that cannot affect sampling). A tau > 0 run is a different ensemble
# and is the natural follow-up; set DB_TAU.
# Kill with:  pkill -f astaroth_deadband.sh ; pkill -f "lambda-deadband"
set -u
cd "$(dirname "$(readlink -f "$0")")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REF=pten_1d5r
HOMOLOG=pten1d5r_study/alt_start/start_homolog.txt   # Drosophila rhopaloa, Hd 175
PROD_T=${PROD_T:-"2 4 16 500"}
PROD_MOVES=${PROD_MOVES:-150000}
PROD_DIR=pten1d5r_study/deadband
DB_LAMBDA=${DB_LAMBDA:-1.0}
DB_TAU=${DB_TAU:-0.0}
DB_K=${DB_K:-4.7515}
DB_ETA=${DB_ETA:-0.00631}
DB_POWER=${DB_POWER:-2.0}
SMOKE_T=${SMOKE_T:-4}
DO_0=${DO_0:-1}
DO_A=${DO_A:-1}
PAR=${PAR:-2}
NEED_MIB=${NEED_MIB:-5500}
STARTED=$(date +%s)

echo "== host"; hostname; date
echo "== deadband lambda $DB_LAMBDA tau $DB_TAU k $DB_K eta $DB_ETA power $DB_POWER"
echo "== grid T = $PROD_T, $PROD_MOVES moves x 2 starts"

launch() {  # out T moves seed start log_step
	local out=$1 T=$2 moves=$3 seed=$4 start=$5 ls=$6
	local flag="" have=0 tag now_free
	LAUNCHED_PID=""
	tag=$(echo "$out" | tr '/' '_')
	# --out is never the last argument below, so the trailing space makes this an exact
	# match (T2 must not match T16 or T2.5).
	if pgrep -af "run_nsites.py" | grep -qF -- "--out $out "; then
		echo "  SKIP $out: a sampler is already writing it."; return 1
	fi
	if [ -f "$out/pars.txt" ]; then
		local missing="" f n_eprot
		for f in data.dat pars.txt generator.npy log.pt start.txt; do
			[ -f "$out/$f" ] || missing="$missing $f"
		done
		n_eprot=$(ls "$out"/eprot/*.pt 2>/dev/null | wc -l)
		if [ -n "$missing" ] || [ "$n_eprot" -lt 4 ]; then
			echo "  SKIP $out: half-written and not resumable (missing$missing, $n_eprot eprot files)."
			echo "            rm -rf $out to start it over."
			return 1
		fi
		have=$(tail -1 "$out/data.dat" 2>/dev/null | awk '{print $1+0}')
		if [ "${have:-0}" -ge "$moves" ]; then
			echo "  SKIP $out: already at $have moves, target $moves."; return 1
		fi
		# --resume refuses if ANY parameter differs from pars.txt: take the seed from there.
		seed=$(awk '$1 == "seed" {print $2}' "$out/pars.txt" | head -1)
		[ -n "$seed" ] || { echo "  SKIP $out: no seed in pars.txt."; return 1; }
		flag="--resume"
	fi
	now_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
	if [ "${now_free:-0}" -lt "$NEED_MIB" ]; then
		echo "  SKIP $out: only ${now_free} MiB free, something else is on the card."; return 1
	fi
	echo "  launch T=$T start=$(basename "$start") -> $out ($flag seed $seed, at ${have:-0} of $moves) $(date +%H:%M)"
	nohup python -u run_nsites.py --ref "$REF" --T "$T" --moves "$moves" --seed "$seed" \
		--grad-mode one_pass --lambda-am 0.0 \
		--lambda-deadband "$DB_LAMBDA" --db-tau "$DB_TAU" --db-k "$DB_K" \
		--db-eta "$DB_ETA" --db-power "$DB_POWER" \
		--out "$out" $flag --start "$start" --log-step "$ls" --print-step "$ls" \
		> "deadband_${tag}.log" 2>&1 &
	LAUNCHED_PID=$!
	return 0
}

# Runs "out|T|moves|seed|start" jobs, at most PAR at a time, waiting for a slot.
run_queue() {  # log_step job...
	local ls=$1; shift
	local running=() job out T moves seed start alive p
	for job in "$@"; do
		IFS='|' read -r out T moves seed start <<< "$job"
		while :; do
			alive=()
			for p in ${running[@]+"${running[@]}"}; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
			running=(${alive[@]+"${alive[@]}"})
			[ "${#running[@]}" -lt "$PAR" ] && break
			sleep 30
		done
		if launch "$out" "$T" "$moves" "$seed" "$start" "$ls"; then
			running+=("$LAUNCHED_PID"); sleep 20
		fi
	done
	for p in ${running[@]+"${running[@]}"}; do wait "$p"; done
}

if [ "$DO_0" = "1" ]; then
	echo; echo "===== PART 0: smoke test  $(date +%H:%M)"
	out=pten1d5r_study/deadband_smoke/T${SMOKE_T}
	rm -rf "$out"   # always fresh: it is two minutes, and it must test the current code
	if ! launch "$out" "$SMOKE_T" 500 777 reference 500; then
		echo "FATAL: the smoke test did not launch."; exit 1
	fi
	wait "$LAUNCHED_PID"
	if [ ! -s "$out/data.dat" ]; then
		echo "FATAL: smoke test wrote no data; see deadband_$(echo "$out" | tr '/' '_').log"
		tail -30 "deadband_$(echo "$out" | tr '/' '_').log" || true
		exit 1
	fi
	echo "--- pars.txt"; cat "$out/pars.txt"
	echo "--- last rows"; tail -3 "$out/data.dat"
	echo "--- acceptance (compare with the U_am chain at the same T: 0.125 at T=4)"
	awk 'NR>1 {n++; a+=$NF} END {if (n) printf "  %d rows, mean last column %.4f\n", n, a/n}' \
		"$out/data.dat"
	python -u compact_data.py --all pten1d5r_study/deadband_smoke || true
fi

if [ "$DO_A" != "1" ]; then
	echo; echo "===== PART A skipped (DO_A=$DO_A)"; exit 0
fi
[ $((PROD_MOVES % 500)) -eq 0 ] || { echo "FATAL: PROD_MOVES must be a multiple of 500."; exit 1; }
echo; echo "===== PART A: production at T = $PROD_T, $PROD_MOVES moves x 2 starts  $(date +%H:%M)"
jobs=()
for T in $PROD_T; do
	jobs+=("$PROD_DIR/T$T/ref|$T|$PROD_MOVES|100|reference")
	jobs+=("$PROD_DIR/T$T/hom|$T|$PROD_MOVES|300|$HOMOLOG")
done
# data.dat is gitignored, so a push mid-run carries nothing unless it has been compacted.
( while :; do sleep 1800; python -u compact_data.py --all "$PROD_DIR" || true; done ) >/dev/null 2>&1 &
COMPACTOR=$!
stop_compactor() { pkill -P "$COMPACTOR" 2>/dev/null; kill "$COMPACTOR" 2>/dev/null; wait "$COMPACTOR" 2>/dev/null || true; }
trap stop_compactor EXIT
run_queue 500 "${jobs[@]}"
stop_compactor
python -u compact_data.py --all "$PROD_DIR" || true
echo; echo "== done $(date +%H:%M); $(( ($(date +%s) - STARTED) / 60 )) min total"
