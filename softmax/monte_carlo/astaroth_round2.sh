#!/usr/bin/env bash
# Everything still owed on the two-start equilibrium question, in priority order.
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo
#   nohup bash astaroth_round2.sh > astaroth_round2.log 2>&1 &
#   tail -f astaroth_round2.log
#
# Two chains at a time, pairs in sequence, and SAFE TO STOP AND RE-LAUNCH at any point: every
# job is a --resume if its directory already holds a run, and a fresh start otherwise, so a
# re-launch picks up where it left off instead of wiping anything. Kill it with
#   pkill -f astaroth_round2.sh ; pkill -f run_nsites.py
#
# PART A -- the homologue-started chains (the supervisor's strictness question).
#   The second start is Drosophila rhopaloa PTEN, Hd 175 from the reference, which folds
#   (2.83 A, TM 0.90). T = 3 and T = 4 already ran: they came down from U 1509 and 1748 to
#   745 and 984, against the reference-started ladder's 667 and 993, so T = 4 has met the
#   reference branch and T = 3 is close and still falling. Both are extended here, and the
#   rest of the ladder is started.
#
#   Above T = 16 this start sits BELOW the equilibrium Hamming distance (175 against 253 at
#   T = 16 and 271 at T = 64), so it no longer brackets the reference start from the far
#   side. It is still the only second start that MOVES up there -- the random partner's
#   acceptance is 0.004 at T = 16 and 0.011 at T = 32, which is 56 and 158 accepted moves in
#   a whole window. So these chains answer a weaker question than at T = 3-8 (is the branch
#   reproducible from elsewhere) rather than the strong one (is it the only branch).
#
#   T = 1 and T = 1.5 are deliberately absent. Acceptance is 0.010 and 0.027 and 222 of 324
#   sites never move at T = 1, so a chain starting 175 substitutions away cannot arrive, the
#   same wall the random starts hit. T = 2 is included as the test of where that wall is.
#
# PART B -- the hot sweep's unfinished chains, plus T = 700.
#   Run by hot_sweep.py itself, which resumes each chain in place, extends only the ones that
#   have not passed their plateau test, and stops the rest. The cap goes from 150000 to
#   300000. T16.rnd and T32.rnd are skipped: at 0.004 and 0.011 acceptance they are frozen
#   glasses and more moves buy nothing. T = 700 is new and splits the gap between T = 500,
#   where the decode still folds at TM 0.63, and T = 1000, where it does not (TM 0.25).
#
# COST. 0.15-0.19 s/move per chain with two running, so 150000 moves is 6.3-8.0 h per pair.
# Part A is four pairs, Part B is about five, so the whole thing is roughly three days and
# the parts are ordered so that stopping early still leaves something complete. Part A alone
# answers the supervisor; Part B sharpens the transition.
set -u
cd "$(dirname "$(readlink -f "$0")")"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

START=pten1d5r_study/alt_start/start_homolog.txt
SEED=${SEED:-300}
MOVES=${MOVES:-150000}            # new chains
EXTEND=${EXTEND:-300000}          # T3 and T4, which already have 150000
MAX_MOVES=${MAX_MOVES:-300000}    # Part B cap
NEED_MIB=${NEED_MIB:-11000}
DO_A=${DO_A:-1}
DO_B=${DO_B:-1}

# T  target_moves
PART_A=(
	"3   $EXTEND"
	"4   $EXTEND"
	"2   $MOVES"
	"6   $MOVES"
	"8   $MOVES"
	"16  $MOVES"
	"32  $MOVES"
	"64  $MOVES"
	# T = 24 and 48 were the only temperatures in the whole study with ONE chain and no
	# partner of any kind: no second seed, and no random start (--random hot begins at 64).
	# These give them one. Added 2026-12-01 at Marco's request.
	"24  $MOVES"
	"48  $MOVES"
)

echo "== host"; hostname; date
[ -f "$START" ] || { echo "FATAL: $START is missing. Run: python alt_start.py report"; exit 1; }
head -1 "$START"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "${free_mib:-0}" -lt "$NEED_MIB" ]; then
	echo "FATAL: only ${free_mib} MiB free; a pair needs ${NEED_MIB}."
	nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
	exit 1
fi

     # Sets LAUNCHED_PID; returns 1 if nothing was started. NOT a command substitution:
     # $(launch ...) would capture the echoes below as well as the pid, and `wait` would then
     # be handed a block of text instead of a process. That is exactly what happened on the
     # first run: every wait failed, so all eight chains started at once and filled the card.
gzip_all() {  # every alt chain that has data, so a push mid-run is readable
	local out
	for out in pten1d5r_study/alt_ref/T*/chain0; do
		[ -f "$out/data.dat" ] && gzip -kf "$out/data.dat"
	done
}

LAUNCHED_PID=""
launch() {  # T target_moves
	local T=$1 target=$2 out="pten1d5r_study/alt_ref/T$1/chain0" flag="--start $START"
	local have=0
	LAUNCHED_PID=""
	if [ -f "$out/pars.txt" ]; then
		# --resume needs the whole restart set; without it the sampler CLEARS the directory.
		local missing=""
		for f in data.dat pars.txt generator.npy log.pt start.txt; do
			[ -f "$out/$f" ] || missing="$missing $f"
		done
		local n_eprot
		n_eprot=$(ls "$out"/eprot/*.pt 2>/dev/null | wc -l)
		if [ -n "$missing" ] || [ "$n_eprot" -lt 4 ]; then
			echo "  SKIP T=$T: $out exists but cannot be resumed (missing$missing, $n_eprot eprot files)."
			return 1
		fi
		have=$(tail -1 "$out/data.dat" 2>/dev/null | awk '{print $1+0}')
		if [ "${have:-0}" -ge "$target" ]; then
			echo "  SKIP T=$T: already at $have moves, target $target."
			return 1
		fi
		flag="--resume"
	fi
	# Belt and braces after the pid bug: never add a chain to a card that is already full.
	local now_free
	now_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
	if [ "${now_free:-0}" -lt 5000 ]; then
		echo "  SKIP T=$T: only ${now_free} MiB free, something else is on the card."
		return 1
	fi
	mkdir -p "$out"
	echo "  launch T=$T -> $out  ($flag, at ${have:-0} of $target)"
	nohup python -u run_nsites.py --ref pten_1d5r --T "$T" --moves "$target" --seed "$SEED" \
		--grad-mode one_pass $flag --log-step 500 --print-step 5000 \
		--out "$out" > "alt_T${T}.log" 2>&1 &
	LAUNCHED_PID=$!
	return 0
}

if [ "$DO_A" = 1 ]; then
	echo; echo "===== PART A: homologue-started chains"
	pids=()
	for spec in "${PART_A[@]}"; do
		set -- $spec
		if launch "$1" "$2"; then
			pids+=("$LAUNCHED_PID")
			sleep 20
		fi
		# Count only chains actually started, so a skipped one does not break the pairing
		# and leave a single chain waiting alone while the next pair starts.
		if [ ${#pids[@]} -ge 2 ]; then
			wait "${pids[@]}"; pids=(); echo "  pair done $(date +%H:%M)"
			# Gzip after EVERY pair, not only at the end: data.dat is gitignored and only
			# the .gz is pushed, so without this a mid-run push carries a stale .gz and the
			# finished chains cannot be read at all. That happened on 2 December.
			gzip_all
		fi
	done
	[ ${#pids[@]} -gt 0 ] && { wait "${pids[@]}"; echo "  last job done $(date +%H:%M)"; gzip_all; }

	echo; echo "== Part A results"
	for spec in "${PART_A[@]}"; do
		set -- $spec
		out="pten1d5r_study/alt_ref/T$1/chain0"
		echo "-- T=$1"; grep -E '^(T|seed|ref|wall_total_s) ' "$out/run_info.txt" 2>/dev/null \
			|| echo "   no run_info.txt: the chain did not finish"
	done
fi

if [ "$DO_B" = 1 ]; then
	echo; echo "===== PART B: finish the hot sweep and add T = 700"
	python -u hot_sweep.py run --random hot --max-moves "$MAX_MOVES" --skip T16.rnd T32.rnd
fi

echo; echo "===== status"; date
python -u hot_sweep.py status
echo
echo "Push:  git add -A softmax/monte_carlo/pten1d5r_study && git commit -m 'round 2' && git push"
echo "Then:  python -u hot_sweep.py frames --per-chain 100 --out pten1d5r_study/hot/frames.tsv"
