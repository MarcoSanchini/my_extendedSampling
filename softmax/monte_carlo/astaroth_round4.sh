#!/usr/bin/env bash
# Four unattended days: make the cold end long enough to settle the T = 2 question, then put
# whatever time is left into the hot end.
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo
#   nohup bash astaroth_round4.sh > astaroth_round4.log 2>&1 &
#   tail -f astaroth_round4.log
#
# Safe to stop and re-launch at any point; every job resumes in place and a chain already at
# its target is skipped. Kill with
#   pkill -f astaroth_round4.sh ; pkill -f run_nsites.py
#
# WHY THESE TARGETS. 10^6 moves on all six cold chains is 78-98 h, which is the whole four days
# with nothing left for the hot end, so the budget goes where the open question is:
#
#   T = 2 to 10^6 on both starts. This is the live question. The homologue chain has been flat
#     at <U> 365 against the reference's 302 since move 120000, R-hat moved only 1.822 -> 1.763
#     when the chain doubled, and the basin test says the two chains OVERLAP in sequence space
#     (+0.39 sd, about five substitutions) while disagreeing in energy. 700000 more moves is
#     35000 accepted against the 15000 so far, which is a real test of "slow" against "stuck".
#   T = 1 and T = 1.5 to 700000 on both starts. At T = 1 the homologue chain is still visibly
#     descending (U 963 -> 150 over 350000, against the reference's 51), so it has not yet
#     earned 10^6; 700000 roughly doubles it and will show whether the descent continues.
#
# ONLY chain0 of each reference pair is extended. R-hat(ref, hom) uses one reference chain, and
# both chains are truncated to the shorter of the two, so a long homologue chain against a short
# reference partner is wasted -- that is exactly what limited T = 48 and T = 64 before. chain1
# only feeds the ref+ref column, which is the weak comparison, so it stays as it is.
#
# PART B, the hot end. hot_sweep.py resumes each chain in place and extends only the ones that
# have not passed their own plateau test, so this is a cap raise from 300000 to 400000 for the
# temperatures where the length rule is still unmet: T64.rnd wants 146000 moves past its plateau
# and has 90000, T96.rnd wants 113000 and has 94000, T96.ref and T500.ref are still drifting on
# Geweke. T192.rnd has tau_U 19198 and wants 384000 past the plateau, which 400000 total cannot
# give, so it is included only so the cap does not silently stop it short.
#
# THE DEADLINE. Nothing new is launched after DEADLINE_H hours, so the card is free again when
# you are back; chains already running are left to finish rather than killed.
set -u
cd "$(dirname "$(readlink -f "$0")")"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SEED=${SEED:-300}
NEED_MIB=${NEED_MIB:-11000}
DEADLINE_H=${DEADLINE_H:-88}
MAX_HOT=${MAX_HOT:-400000}
DO_A=${DO_A:-1}
DO_B=${DO_B:-1}
STARTED=$(date +%s)

HOM=pten1d5r_study/alt_start/start_homolog.txt
NEAR63=pten1d5r_study/alt_start/start_near63.txt
NEAR117=pten1d5r_study/alt_start/start_near117.txt

# T  target  out_dir  start_file ("-" for a reference chain, which is always a resume here)
PART_A=(
	"2    1000000  pten1d5r_study/alt_ref/T2/chain0      $HOM"
	"2    1000000  pten1d5r_study/equil_ref/T2/chain0    -"
	"1     700000  pten1d5r_study/alt_ref/T1/chain0      $NEAR63"
	"1     700000  pten1d5r_study/equil_ref/T1/chain0    -"
	"1.5   700000  pten1d5r_study/alt_ref/T1.5/chain0    $NEAR117"
	"1.5   700000  pten1d5r_study/equil_ref/T1.5/chain0  -"
)

echo "== host"; hostname; date
# Round 3's T = 1.5 chain may still be going. Two processes writing one output directory would
# corrupt both, and this script resumes directories rather than creating them, so refuse to
# start while any sampler is running. Wait for it, or pass FORCE=1 if you know it is unrelated.
if pgrep -af "run_nsites.py" > /dev/null && [ "${FORCE:-0}" != 1 ]; then
	echo "FATAL: a sampler is already running:"
	pgrep -af "run_nsites.py"
	echo "Wait for it to finish and re-launch; this script resumes in place, so nothing is"
	echo "lost by waiting. FORCE=1 starts anyway: each directory is then checked on its own,"
	echo "and one already being written is skipped rather than resumed."
	exit 1
fi
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "${free_mib:-0}" -lt "$NEED_MIB" ]; then
	echo "FATAL: only ${free_mib} MiB free; a pair needs ${NEED_MIB}."
	nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
	exit 1
fi

past_deadline() {
	local used=$(( ($(date +%s) - STARTED) / 60 ))
	if [ "$used" -ge $(( DEADLINE_H * 60 )) ]; then
		echo "  DEADLINE: ${used} min used of $(( DEADLINE_H * 60 )), launching nothing further."
		return 0
	fi
	return 1
}

gzip_all() {  # data.dat is gitignored and only the .gz is pushed, so refresh it every pair
	local out
	for out in pten1d5r_study/alt_ref/T*/chain0 pten1d5r_study/equil_ref/T*/chain*; do
		[ -f "$out/data.dat" ] && gzip -kf "$out/data.dat"
	done
	return 0
}

# Sets LAUNCHED_PID; returns 1 if nothing started. NEVER $(launch ...): that captures these
# echoes along with the pid and `wait` is then handed text, which once started eight chains at
# the same time and filled the card.
LAUNCHED_PID=""
launch() {  # T target out_dir start_file_or_dash
	local T=$1 target=$2 out=$3 start=$4 flag="" have=0 tag use_seed="$SEED"
	LAUNCHED_PID=""
	tag=$(echo "$out" | tr '/' '_')
	# Never launch a second process on a directory that is already being written: that is the
	# one way to corrupt a chain beyond recovery. Checked PER DIRECTORY so an unrelated chain
	# running elsewhere does not block the whole script.
	if pgrep -af "run_nsites.py" | grep -qF -- "--out $out"; then
		echo "  SKIP $out: a sampler is already writing it."
		return 1
	fi
	if [ -f "$out/pars.txt" ]; then
		# --resume needs the whole restart set; WITHOUT it the sampler CLEARS the directory.
		local missing="" f n_eprot
		for f in data.dat pars.txt generator.npy log.pt start.txt; do
			[ -f "$out/$f" ] || missing="$missing $f"
		done
		n_eprot=$(ls "$out"/eprot/*.pt 2>/dev/null | wc -l)
		if [ -n "$missing" ] || [ "$n_eprot" -lt 4 ]; then
			echo "  SKIP $out: cannot be resumed (missing$missing, $n_eprot eprot files)."
			return 1
		fi
		have=$(tail -1 "$out/data.dat" 2>/dev/null | awk '{print $1+0}')
		if [ "${have:-0}" -ge "$target" ]; then
			echo "  SKIP $out: already at $have moves, target $target."
			return 1
		fi
		# --resume refuses if any parameter differs from pars.txt, and the SEED differs by
		# chain: equil_ref/T2/chain0 is 100, equil_ref/T1 and T1.5 chain0 are 200, the
		# alt_ref chains are 300. So take the seed FROM the run being resumed rather than
		# from this script, which got T2's reference chain killed on the first launch.
		use_seed=$(awk '$1 == "seed" {print $2}' "$out/pars.txt" | head -1)
		[ -n "$use_seed" ] || use_seed="$SEED"
		flag="--resume"
	elif [ "$start" = "-" ]; then
		echo "  SKIP $out: no run there to resume, and this entry is a reference chain."
		return 1
	else
		[ -f "$start" ] || { echo "  SKIP $out: start file $start is missing."; return 1; }
		flag="--start $start"
	fi
	past_deadline && return 1
	local now_free
	now_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
	if [ "${now_free:-0}" -lt 5000 ]; then
		echo "  SKIP $out: only ${now_free} MiB free, something else is on the card."
		return 1
	fi
	mkdir -p "$out"
	echo "  launch T=$T -> $out  ($flag, seed $use_seed, at ${have:-0} of $target)  $(date +%H:%M)"
	nohup python -u run_nsites.py --ref pten_1d5r --T "$T" --moves "$target" --seed "$use_seed" \
		--grad-mode one_pass $flag --log-step 500 --print-step 5000 \
		--out "$out" > "r4_${tag}.log" 2>&1 &
	LAUNCHED_PID=$!
	return 0
}

if [ "$DO_A" = 1 ]; then
	echo; echo "===== PART A: the cold chains"
	pids=()
	for spec in "${PART_A[@]}"; do
		set -- $spec
		if launch "$1" "$2" "$3" "$4"; then
			pids+=("$LAUNCHED_PID")
			sleep 20
		fi
		if [ ${#pids[@]} -ge 2 ]; then
			wait "${pids[@]}"; pids=(); echo "  pair done $(date +%H:%M)"; gzip_all
		fi
	done
	if [ ${#pids[@]} -gt 0 ]; then
		wait "${pids[@]}"; echo "  last job done $(date +%H:%M)"; gzip_all
	fi
	echo; echo "== Part A state"
	for spec in "${PART_A[@]}"; do
		set -- $spec
		[ -f "$3/data.dat" ] && echo "  T=$1 $3  move $(tail -1 "$3/data.dat" | awk '{print $1}') of $2"
	done
	python -u hot_sweep.py rhat --T 1 1.5 2 || true
fi

if [ "$DO_B" = 1 ] && ! past_deadline; then
	echo; echo "===== PART B: the hot end, cap raised to $MAX_HOT"
	python -u hot_sweep.py run --random hot --max-moves "$MAX_HOT" \
		--only T64.ref T64.rnd T96.ref T96.rnd T192.rnd T500.ref
	gzip_all
fi

echo; echo "== done $(date). Next:"
echo "  python plot_sweep.py                       # all figures, including basin_test"
echo "  python hot_sweep.py rhat                   # the table"
echo "  find pten1d5r_study -name data.dat -execdir gzip -kf data.dat \;   # before pushing"
echo "  git add -A pten1d5r_study && git commit -m 'round 4' && git push"
