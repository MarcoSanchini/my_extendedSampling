#!/usr/bin/env bash
# Round 5: extend the REFERENCE partners at the hot end, which are the thinnest windows on
# the ladder, and optionally push the two cold chains that are still approaching.
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo
#   nohup bash astaroth_round5.sh > astaroth_round5.log 2>&1 &
#   tail -f astaroth_round5.log
#
# Safe to stop and re-launch: every job resumes in place and a chain already at its target is
# skipped. Kill with
#   pkill -f astaroth_round5.sh ; pkill -f run_nsites.py
#
# WHY A. Round 4 settled T = 2 (10^6 moves on both starts, <U> 301 against 321, z -1.4) and left
# the hot end lopsided: the homologue chains at T = 24, 32, 48 and 64 have 150000 moves each
# while their REFERENCE partners are still at 30000, so R-hat and the <U> comparison run on
# 17701-67101 moves -- the thinnest windows anywhere on the ladder. T = 64 currently reads a
# 4.6 sigma disagreement in <U> (5747 against 5984) and T = 32 reads -2.3 sigma; both need a
# partner of comparable length before that can be called a disagreement rather than a thin
# window. Three chains of 120000 moves each, two at a time, is ~9 h. T = 24 is left out (its
# partner has 70000 moves and z is -0.4, so it is the one that is not hurting); A24=1 adds it.
#
# PART B runs straight after Part A in the same launch, so nothing has to be started by hand at
# midnight: T = 1 to T1_TARGET (its homologue chain is descending fastest right at the end,
# <U> 78 over the last 50000 against the reference's 52) and T = 1.5 to T15_TARGET (the slow
# one, ~2 U per 50000 moves with 50 to close). DO_B=0 stops after Part A.
#
# THE WHOLE QUEUE IS ABOUT 71 h: Part A ~9 h (two pairs: T64+T32, then T48 alone), Part B ~62 h
# (T = 1 adds 500000 moves to each chain of its pair, ~24 h; T = 1.5 adds 800000, ~38 h). If
# the supervisor meeting lands before that, Part A plus the T = 1 pair is the first ~33 h and
# finishing early costs nothing -- every chain resumes in place. To aim at a shorter slot, set
# T1_TARGET=1000000 T15_TARGET=1200000 (~14 h and ~24 h) instead of killing it mid-pair.
#
# PART C, also off by default: the quench from above at T = 2. Five well-separated T = 4
# equilibrium sequences rerun as independent replicas at T = 2 (~10 h). Splitting between
# <U> 302 and 365 would demonstrate ergodicity breaking below T ~ 3; all five converging on
# 302 would say the sampler mixes there regardless of where it starts. Needs the start files
# written first (quench_starts.py is not written yet), so it only prints its plan.
set -u
cd "$(dirname "$(readlink -f "$0")")"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NEED_MIB=${NEED_MIB:-11000}
# A then B unattended is ~71 h, so the deadline has to clear it or B would be refused
# halfway through; nothing new starts after it, chains already running are left to finish.
DEADLINE_H=${DEADLINE_H:-96}
DO_A=${DO_A:-1}
DO_B=${DO_B:-1}
DO_C=${DO_C:-0}
A24=${A24:-0}             # 1 also tops up the T=24 reference chain (70000 -> 150000, ~4 h)
HOT_TARGET=${HOT_TARGET:-150000}
T1_TARGET=${T1_TARGET:-1200000}
T15_TARGET=${T15_TARGET:-1500000}
STARTED=$(date +%s)

NEAR63=pten1d5r_study/alt_start/start_near63.txt
NEAR117=pten1d5r_study/alt_start/start_near117.txt

# T  target  out_dir  start_file ("-" for a reference chain, which is always a resume here)
PART_A=(
	"64   $HOT_TARGET  pten1d5r_study/equil/T64/chain0   -"
	"32   $HOT_TARGET  pten1d5r_study/equil/T32/chain0   -"
	"48   $HOT_TARGET  pten1d5r_study/hot/T48/chain0     -"
)
[ "$A24" = 1 ] && PART_A+=("24   $HOT_TARGET  pten1d5r_study/hot/T24/chain0     -")
# The cold end. Each pair runs concurrently, so the cost is the moves ADDED to one chain:
# T = 1 adds 500000 (~24 h) and T = 1.5 adds 800000 (~38 h) at 0.17 s/move. Trim with
# T1_TARGET / T15_TARGET if the slot is shorter than that.
PART_B=(
	"1    $T1_TARGET  pten1d5r_study/alt_ref/T1/chain0     $NEAR63"
	"1    $T1_TARGET  pten1d5r_study/equil_ref/T1/chain0   -"
	"1.5  $T15_TARGET pten1d5r_study/alt_ref/T1.5/chain0   $NEAR117"
	"1.5  $T15_TARGET pten1d5r_study/equil_ref/T1.5/chain0 -"
)

echo "== host"; hostname; date
# Two processes writing one output directory would corrupt both, and this script resumes
# directories rather than creating them, so refuse to start while any sampler is running.
if pgrep -af "run_nsites.py" > /dev/null && [ "${FORCE:-0}" != 1 ]; then
	echo "FATAL: a sampler is already running:"
	pgrep -af "run_nsites.py"
	echo "Wait for it and re-launch; this script resumes in place, so nothing is lost by"
	echo "waiting. FORCE=1 starts anyway: each directory is then checked on its own, and one"
	echo "already being written is skipped rather than resumed."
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

compact_all() {  # data.dat is gitignored; what gets pushed is data_acc.dat.gz (accepted rows)
	python -u compact_data.py --all pten1d5r_study || true
	return 0
}

# Sets LAUNCHED_PID; returns 1 if nothing started. NEVER $(launch ...): that captures these
# echoes along with the pid, and `wait` handed text once started eight chains at a time.
LAUNCHED_PID=""
launch() {  # T target out_dir start_file_or_dash
	local T=$1 target=$2 out=$3 start=$4 flag="" have=0 tag use_seed=""
	LAUNCHED_PID=""
	tag=$(echo "$out" | tr '/' '_')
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
		# --resume refuses if any parameter differs from pars.txt, and the seed differs by
		# chain, so take it from the run being resumed, never from this script.
		use_seed=$(awk '$1 == "seed" {print $2}' "$out/pars.txt" | head -1)
		[ -n "$use_seed" ] || { echo "  SKIP $out: no seed in pars.txt."; return 1; }
		flag="--resume"
	elif [ "$start" = "-" ]; then
		echo "  SKIP $out: no run there to resume, and this entry is a reference chain."
		return 1
	else
		[ -f "$start" ] || { echo "  SKIP $out: start file $start is missing."; return 1; }
		echo "  SKIP $out: it has no pars.txt, so this would CREATE a chain; round 5 only"
		echo "            extends existing ones. Launch a new chain deliberately, not here."
		return 1
	fi
	past_deadline && return 1
	local now_free
	now_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
	if [ "${now_free:-0}" -lt 5000 ]; then
		echo "  SKIP $out: only ${now_free} MiB free, something else is on the card."
		return 1
	fi
	echo "  launch T=$T -> $out  ($flag, seed $use_seed, at ${have:-0} of $target)  $(date +%H:%M)"
	nohup python -u run_nsites.py --ref pten_1d5r --T "$T" --moves "$target" --seed "$use_seed" \
		--grad-mode one_pass $flag --log-step 500 --print-step 5000 \
		--out "$out" > "r5_${tag}.log" 2>&1 &
	LAUNCHED_PID=$!
	return 0
}

run_part() {  # name, then the specs
	local name=$1; shift
	local pids=() spec
	echo; echo "===== PART $name"
	for spec in "$@"; do
		set -- $spec
		if launch "$1" "$2" "$3" "$4"; then
			pids+=("$LAUNCHED_PID")
			sleep 20
		fi
		if [ ${#pids[@]} -ge 2 ]; then
			wait "${pids[@]}"; pids=(); echo "  pair done $(date +%H:%M)"; compact_all
		fi
	done
	if [ ${#pids[@]} -gt 0 ]; then
		wait "${pids[@]}"; echo "  last job done $(date +%H:%M)"; compact_all
	fi
}

echo
echo "== queue: DO_A=$DO_A (hot partners -> $HOT_TARGET, A24=$A24)  DO_B=$DO_B (T=1 -> $T1_TARGET,"
echo "          T=1.5 -> $T15_TARGET)  deadline ${DEADLINE_H} h from now"

if [ "$DO_A" = 1 ]; then
	run_part "A: the hot reference partners" "${PART_A[@]}"
	python -u hot_sweep.py rhat --T 24 32 48 64 || true
fi

# Part B follows A in the same run. past_deadline only stops NEW launches, so A overrunning
# cannot leave B half-started: each of its chains is checked again at its own launch.
if [ "$DO_B" = 1 ] && ! past_deadline; then
	run_part "B: the cold end" "${PART_B[@]}"
	python -u hot_sweep.py rhat --T 1 1.5 2 || true
elif [ "$DO_B" = 1 ]; then
	echo; echo "===== PART B skipped: the deadline passed during Part A."
	echo "      Re-launch with DO_A=0 to run it; every chain resumes in place."
fi

if [ "$DO_C" = 1 ]; then
	echo; echo "===== PART C: quench from above at T = 2 -- NOT IMPLEMENTED YET"
	echo "  Needs five start files taken from well-separated T = 4 equilibrium frames."
	echo "  Ask for quench_starts.py first; this part is a placeholder so the plan is in"
	echo "  one place with the rest of the queue."
fi

echo; echo "== done $(date). Next:"
echo "  python compact_data.py --all pten1d5r_study   # refresh what gets pushed"
echo "  python plot_sweep.py                          # all figures, including basin_test"
echo "  python hot_sweep.py rhat                      # the table, with N_eff and z"
echo "  git add -A pten1d5r_study && git commit -m 'round 5' && git push"
