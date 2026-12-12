#!/usr/bin/env bash
# Temperature sweep with the LOG-QUADRATIC energy U = f(U_am): the attention energy read as the
# RMSD in angstroms that the all-T fit of 2026-12-11 predicts. T is in angstroms too.
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo && git pull && \
#     nohup bash astaroth_logquad.sh > astaroth_logquad.log 2>&1 &
#   tail -f astaroth_logquad.log
#
#   PART 0  smoke test, ~2 min: one 400-move chain, then logquad_sweep.py smoke checks that the
#           logged U equals f(U_am) on every row. The script STOPS if it does not.
#   PART A  pilot, 9 temperatures x 2 starts x PILOT_MOVES (5000) moves, ~1.5 h two at a time:
#           acceptance, s/move, where each start goes, and where folding breaks. Then
#           logquad_sweep.py pilot prints the table. Part B is OFF until you pass PROD_T.
#   PART B  production: two chains at each PROD_T, one from the reference (seed 100), one from
#           the Drosophila homologue at Hd 175 (seed 300), PROD_MOVES each, then the
#           equilibrium verdict with the ladder's rule (logquad_sweep.py verdict).
#
# PILOT GRID. A mapped chain at T_f near U_am behaves like a U_am chain at T_f / f'(U_am), so
# the ladder translates to T_f ~ 0.0022 (T_am 1), 0.0030 (8), 0.0052 (16), 0.018 (64),
# 0.19 (500), 0.35 (700), 3.5 (1000). The cold end is NOT monotone (see logquad_sweep.py):
# between T_f ~ 0.0017 and 0.0022 there should be two stable states, a T=1-like one and a
# T=4-5-like one, so four of the nine pilot points sit around that window.
#
# dt: every chain uses --dt-T-equiv, i.e. the dt rule at the U_am temperature it corresponds
# to, times sqrt(T_equiv/T_f). That makes the noise and the drift of each proposal the same as
# the U_am chain's at T_equiv (run_nsites.py explains why); without it, dt would follow the
# tiny T_f and the chain would barely move.
#
# Safe to stop and re-launch: a chain at its target is skipped, a shorter one is resumed.
# Kill with:  pkill -f astaroth_logquad.sh ; pkill -f "energy-map logquad"
set -u
cd "$(dirname "$(readlink -f "$0")")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REF=pten_1d5r
HOMOLOG=pten1d5r_study/alt_start/start_homolog.txt   # Drosophila rhopaloa, Hd 175
SMOKE_T=${SMOKE_T:-0.003}
PILOT_T=${PILOT_T:-"0.0012 0.0016 0.0019 0.0025 0.0052 0.018 0.19 0.35 1.0"}
PILOT_MOVES=${PILOT_MOVES:-5000}
PILOT_DIR=pten1d5r_study/logquad_pilot
DO_0=${DO_0:-1}
DO_A=${DO_A:-1}
PROD_T=${PROD_T:-}                     # e.g. PROD_T="0.0015 0.003 0.018 0.35"
PROD_MOVES=${PROD_MOVES:-150000}
PROD_RFLOOR=${PROD_RFLOOR:-1.0}       # tolerance in angstroms; 0 disables the floor
PROD_DIR=pten1d5r_study/logquad
PAR=${PAR:-2}                          # chains at once; each needs ~5 GB
NEED_MIB=${NEED_MIB:-5500}             # free memory required before EACH launch
STARTED=$(date +%s)

echo "== host"; hostname; date
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
python -u logquad_sweep.py tequiv 1 > /dev/null || { echo "FATAL: logquad_sweep.py does not run"; exit 1; }
[ -f "$HOMOLOG" ] || { echo "FATAL: $HOMOLOG is missing"; exit 1; }

# Sets LAUNCHED_PID; returns 1 if nothing started. NEVER $(launch ...): that captures these
# echoes along with the pid, and once handed `wait` text and started eight chains at once.
LAUNCHED_PID=""
launch() {  # out T moves seed start(reference|file) log_step [extra run_nsites flags]
	local out=$1 T=$2 moves=$3 seed=$4 start=$5 ls=$6; shift 6
	local extra=("$@")
	local flag="" have=0 tag teq now_free
	LAUNCHED_PID=""
	tag=$(echo "$out" | tr '/' '_')
	# --out is never the last argument of the launch below, so the trailing space makes this an
	# exact match (T0.0019 must not match T0.00190).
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
	teq=$(python -u logquad_sweep.py tequiv "$T" | awk '{print $2}')
	echo "  launch T_f=$T (T_equiv $teq) start=$(basename "$start") -> $out ($flag seed $seed, at ${have:-0} of $moves) $(date +%H:%M)"
	nohup python -u run_nsites.py --ref "$REF" --T "$T" --moves "$moves" --seed "$seed" \
		--grad-mode one_pass --energy-map logquad --dt-T-equiv "$teq" \
		${extra[@]+"${extra[@]}"} \
		--out "$out" $flag --start "$start" --log-step "$ls" --print-step "$ls" \
		> "logquad_${tag}.log" 2>&1 &
	LAUNCHED_PID=$!
	return 0
}

# Runs "out|T|moves|seed|start" jobs, at most PAR at a time, waiting for a slot.
run_queue() {  # log_step job...
	local ls=$1; shift
	local running=() job out T moves seed start extra alive p
	for job in "$@"; do
		IFS='|' read -r out T moves seed start extra <<< "$job"
		while :; do
			alive=()
			for p in ${running[@]+"${running[@]}"}; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
			running=(${alive[@]+"${alive[@]}"})
			[ "${#running[@]}" -lt "$PAR" ] && break
			sleep 30
		done
		# extra is passed through the job string, which is split on '|', so it carries no
		# spaces: an underscore stands for the space between a flag and its value.
		if launch "$out" "$T" "$moves" "$seed" "$start" "$ls" ${extra:+${extra//_/ }}; then
			running+=("$LAUNCHED_PID"); sleep 20
		fi
	done
	for p in ${running[@]+"${running[@]}"}; do wait "$p"; done
}

if [ "$DO_0" = 1 ]; then
	echo; echo "===== PART 0: smoke test  $(date +%H:%M)"
	out=pten1d5r_study/logquad_smoke/T${SMOKE_T}
	rm -rf "$out"   # always fresh: it is two minutes, and it must test the current code
	launch "$out" "$SMOKE_T" 400 777 reference 100 && wait "$LAUNCHED_PID"
	if ! python -u logquad_sweep.py smoke "$out"; then
		echo "FATAL: smoke test failed; see logquad_$(echo "$out" | tr '/' '_').log"; exit 1
	fi
	# data.dat is gitignored under pten1d5r_study: without this the push carries only
	# pars.txt and wall.dat, and the chain cannot be read in the cloud.
	python -u compact_data.py --all pten1d5r_study/logquad_smoke || true
fi

if [ "$DO_A" = 1 ]; then
	[ $((PILOT_MOVES % 100)) -eq 0 ] || { echo "FATAL: PILOT_MOVES must be a multiple of 100."; exit 1; }
	echo; echo "===== PART A: pilot, $PILOT_MOVES moves x 2 starts at T_f = $PILOT_T  $(date +%H:%M)"
	jobs=()
	for T in $PILOT_T; do
		jobs+=("$PILOT_DIR/T$T/ref|$T|$PILOT_MOVES|100|reference")
		jobs+=("$PILOT_DIR/T$T/hom|$T|$PILOT_MOVES|300|$HOMOLOG")
	done
	run_queue 100 "${jobs[@]}"
	echo; echo "===== PART A report  $(date +%H:%M)"
	python -u compact_data.py --all "$PILOT_DIR" || true
	python -u logquad_sweep.py pilot "$PILOT_DIR" || true
fi

# --------------------------------------------------------------------------- PART A2
# Two follow-ups the first pilot made necessary.
#
# (1) THE RUNAWAY TEST. The dictionary says T_am = 1 to 2.5 is thermodynamically unstable
#     under the mapped energy. A chain STARTED in one of those ensembles must therefore
#     leave it, upward, however long it is run -- it cannot simply be slow. The two
#     equilibrated cold frames are start_T2_typical.txt (Hd 80, U_am 306) and
#     start_T3_typical.txt (Hd 130, U_am 647).
# (2) THE FLOOR. With u_floor = 1 the map has infinite slope at the reference: the cheapest
#     single mutation (dU_am = 4.8) costs e^17 at T_f = 0.0019, and the reference-started
#     chains of the first pilot accepted NOTHING in 5000 moves at every T_f up to 0.0052.
#     --map-rfloor r0 makes the energy flat below r0, which is also where the fit stops
#     being measurable. r0 = 1 A frees every single mutant; the chain should then leave the
#     reference and the two starts can be compared at a cold temperature for the first time.
DO_A2=${DO_A2:-0}
A2_DIR=pten1d5r_study/logquad_pilot2
A2_MOVES=${A2_MOVES:-5000}
A2_RFLOOR=${A2_RFLOOR:-1.0}
EQ2=pten1d5r_study/equil_frames/start_T2_typical.txt
EQ3=pten1d5r_study/equil_frames/start_T3_typical.txt
if [ "$DO_A2" = 1 ]; then
	echo; echo "===== PART A2: runaway test and the r-floor, $A2_MOVES moves each  $(date +%H:%M)"
	jobs=()
	for T in 0.0019 0.0025; do
		jobs+=("$A2_DIR/runaway_T$T/eqT2|$T|$A2_MOVES|410|$EQ2|")
		jobs+=("$A2_DIR/runaway_T$T/eqT3|$T|$A2_MOVES|420|$EQ3|")
	done
	for T in 0.0019 0.0052; do
		jobs+=("$A2_DIR/rfloor_T$T/ref|$T|$A2_MOVES|100|reference|--map-rfloor_$A2_RFLOOR")
		jobs+=("$A2_DIR/rfloor_T$T/hom|$T|$A2_MOVES|300|$HOMOLOG|--map-rfloor_$A2_RFLOOR")
	done
	run_queue 100 "${jobs[@]}"
	python -u compact_data.py --all "$A2_DIR" || true
	python -u logquad_sweep.py pilot "$A2_DIR" || true
fi

if [ -z "$PROD_T" ]; then
	echo; echo "===== PART B skipped: no PROD_T. Read the table above, then"
	echo "      PROD_T=\"<four T_f>\" DO_0=0 DO_A=0 nohup bash astaroth_logquad.sh > astaroth_logquad_prod.log 2>&1 &"
	exit 0
fi

[ $((PROD_MOVES % 500)) -eq 0 ] || { echo "FATAL: PROD_MOVES must be a multiple of 500."; exit 1; }
echo; echo "===== PART B: production at T_f = $PROD_T, $PROD_MOVES moves x 2 starts  $(date +%H:%M)"
PROD_EXTRA=""
[ "$PROD_RFLOOR" = "0" ] || PROD_EXTRA="--map-rfloor_$PROD_RFLOOR"
echo "      r-floor: ${PROD_EXTRA:-none}"
jobs=()
for T in $PROD_T; do
	jobs+=("$PROD_DIR/T$T/ref|$T|$PROD_MOVES|100|reference|$PROD_EXTRA")
	jobs+=("$PROD_DIR/T$T/hom|$T|$PROD_MOVES|300|$HOMOLOG|$PROD_EXTRA")
done
# data.dat is gitignored, so a push mid-run carries nothing unless it has been compacted.
# Compact every 30 min while the queue runs, and once more at the end.
( while :; do sleep 1800; python -u compact_data.py --all "$PROD_DIR" >/dev/null 2>&1 || true; done ) &
COMPACTOR=$!
trap 'kill $COMPACTOR 2>/dev/null' EXIT
run_queue 500 "${jobs[@]}"
kill $COMPACTOR 2>/dev/null
python -u compact_data.py --all "$PROD_DIR" || true
echo; echo "===== PART B verdict  $(date +%H:%M)"
python -u logquad_sweep.py verdict "$PROD_DIR" || true
echo; echo "== done $(date +%H:%M); $(( ($(date +%s) - STARTED) / 60 )) min total"
