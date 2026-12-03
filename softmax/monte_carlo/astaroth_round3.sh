#!/usr/bin/env bash
# The cold end of the two-start equilibrium test: T = 2 finished, and T = 1.5 and T = 1 run
# for the first time.
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo
#   nohup bash astaroth_round3.sh > astaroth_round3.log 2>&1 &
#   tail -f astaroth_round3.log
#
# Safe to stop and re-launch at any point: every chain is a --resume if its directory already
# holds a restartable run, a fresh start otherwise, and a chain already at its target is
# skipped. Kill it with
#   pkill -f astaroth_round3.sh ; pkill -f run_nsites.py
#
# WHY THE STARTS DIFFER BY TEMPERATURE. The Drosophila homologue, Hd 175, was the right second
# start from T = 3 up: far outside those ensembles and energetically above them, so it relaxes
# downward into the reference branch, and R-hat(ref, hom) now passes at T = 3, 4, 6, 8, 16, 24,
# 32 and 48. At the cold end it is the wrong one. The descent costs about 79 ACCEPTED moves per
# unit of Hamming distance closed (measured on the T = 2 chain: Hd 175 -> 85 in 150000 moves at
# acceptance 0.047), and acceptance falls to 0.027 at T = 1.5 and 0.010 at T = 1, so arriving
# from Hd 175 would need roughly 371000 moves at T = 1.5 and 1.2 million at T = 1 -- 51 to 64
# hours for the T = 1 chain alone, and that is a floor, since the T = 2 chain had the shortest
# trip of the three and still stopped 11 units short.
#
# It is also unnecessary. Overdispersion only has to beat the ensemble's own spread, and the
# cold ensembles are narrow: the sampled sequences reach Hd 28 from the reference at T = 1 and
# Hd 59 at T = 1.5, at the 100th percentile. Marco chose the cautious pair on 3 December:
# ELECTROPHORUS ELECTRICUS at Hd 63 for T = 1, which is 2.3 times that ensemble's maximum
# distance, and MYTILUS at Hd 117, twice T = 1.5's. Both fold (2.3-2.6 A, TM 0.90-0.93) and
# both come from the same 913 full-coverage natural PTENs the Drosophila sequence came from.
# The fold check is re-run here before anything starts, because a start that does not fold
# would answer nothing.
#
# WHAT THAT COSTS, at 79 accepted moves per unit: T = 1 closes 63 - 18 = 45 units, so about
# 3550 accepted moves and 345000 total at acceptance 0.0103; T = 1.5 closes 117 - 47 = 70
# units, about 5530 accepted and 203000 total at 0.0272. Targets below carry some margin.
#
# T = 2 keeps the Drosophila start, because that chain already exists at 150000 moves and the
# open question there is specifically whether its 25% residual gap in U is a second basin or a
# slow last stretch. A different start would not answer that question.
#
# COST. Part 0 is CPU plus seconds of GPU. Part 1 pairs T = 2 (150000 moves still owed) with
# T = 1 (350000), then runs T = 1.5 (250000). Roughly 22 h in all: the pair runs at 0.15-0.19
# s/move each until T = 2 finishes at about 8 h, T = 1 then speeds up to 0.1118 alone, and
# T = 1.5 follows. T = 2 is first so that stopping early still leaves it answered, which is
# the piece that was asked for, and T = 1 is its partner because it is the longest chain and
# should start as early as possible. Compare 51-64 h for T = 1 from Drosophila.
set -u
cd "$(dirname "$(readlink -f "$0")")"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SEED=${SEED:-300}
NEED_MIB=${NEED_MIB:-11000}
DO_0=${DO_0:-1}
DO_1=${DO_1:-1}
BANDS=${BANDS:-"40 50 60 70 90 110"}
# Marco's choice of 3 December, deliberately farther out than the cheapest option.
HD_T1=${HD_T1:-63}       # Electrophorus electricus
HD_T15=${HD_T15:-117}    # Mytilus

HOM=pten1d5r_study/alt_start/start_homolog.txt         # Drosophila, Hd 175
BANDS_TSV=pten1d5r_study/alt_start/bands.tsv
BANDS_CSV=pten1d5r_study/alt_start/bands_scores.csv
NEAR_T1=pten1d5r_study/alt_start/start_near${HD_T1}.txt
NEAR_T15=pten1d5r_study/alt_start/start_near${HD_T15}.txt

# T  target_moves  start_file
CHAINS=(
	"2    300000  $HOM"
	"1    350000  $NEAR_T1"
	"1.5  250000  $NEAR_T15"
)

echo "== host"; hostname; date
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "${free_mib:-0}" -lt "$NEED_MIB" ]; then
	echo "FATAL: only ${free_mib} MiB free; a pair needs ${NEED_MIB}."
	nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
	exit 1
fi

# ---------------------------------------------------------------- Part 0: the two cold starts
if [ "$DO_0" = 1 ]; then
	echo; echo "===== PART 0: mine and fold-check the cold starts"
	if [ ! -f "$BANDS_TSV" ]; then
		python -u alt_start.py mine --top 3 --bands $BANDS --band-width 8 --out "$BANDS_TSV" || exit 1
	else
		echo "  $BANDS_TSV exists, keeping it"
	fi
	if [ ! -f "$BANDS_CSV" ]; then
		# Seconds on the GPU: nine sequences, two-step decode each. --recheck-am fills U_am,
		# which these sequences have no logged value for.
		python -u energy_vs_rmsd.py score --ref pten_1d5r --frames "$BANDS_TSV" \
			--out "$BANDS_CSV" --noise-frames 0 --recheck-am 12 || exit 1
	else
		echo "  $BANDS_CSV exists, keeping it"
	fi
	# Nearest folding candidate to each target distance, not the farthest.
	python -u alt_start.py report --frames "$BANDS_TSV" --scores "$BANDS_CSV" \
		--near-hd "$HD_T1" --out "$NEAR_T1" || exit 1
	python -u alt_start.py report --frames "$BANDS_TSV" --scores "$BANDS_CSV" \
		--near-hd "$HD_T15" --out "$NEAR_T15" || exit 1
fi

for f in "$HOM" "$NEAR_T1" "$NEAR_T15"; do
	[ -f "$f" ] || { echo "FATAL: $f is missing; re-run with DO_0=1."; exit 1; }
	echo "  start: $(head -1 "$f")"
done

gzip_all() {  # every alt chain that has data, so a push mid-run is readable
	local out
	for out in pten1d5r_study/alt_ref/T*/chain0; do
		[ -f "$out/data.dat" ] && gzip -kf "$out/data.dat"
	done
	return 0
}

# Sets LAUNCHED_PID; returns 1 if nothing was started. NEVER call as $(launch ...): that
# captures these echoes along with the pid, and `wait` is then handed a block of text. On
# 1 December that failure started eight chains at once and filled the card.
LAUNCHED_PID=""
launch() {  # T target_moves start_file
	local T=$1 target=$2 start=$3 out="pten1d5r_study/alt_ref/T$1/chain0" flag=""
	local have=0
	LAUNCHED_PID=""
	flag="--start $start"
	if [ -f "$out/pars.txt" ]; then
		# --resume needs the whole restart set; WITHOUT it the sampler CLEARS the directory.
		local missing=""
		local f
		for f in data.dat pars.txt generator.npy log.pt start.txt; do
			[ -f "$out/$f" ] || missing="$missing $f"
		done
		local n_eprot
		n_eprot=$(ls "$out"/eprot/*.pt 2>/dev/null | wc -l)
		if [ -n "$missing" ] || [ "$n_eprot" -lt 4 ]; then
			echo "  SKIP T=$T: $out exists but cannot be resumed (missing$missing, $n_eprot eprot files)."
			echo "         rm -rf $out  if you want it started fresh."
			return 1
		fi
		# A resume must not silently change the start: that would mix two chains in one file.
		if ! head -1 "$out/start.txt" | grep -qF "$(basename "$start")"; then
			echo "  SKIP T=$T: $out was started from $(head -1 "$out/start.txt")"
			echo "         which is not $start. Use a different directory for a different start."
			return 1
		fi
		have=$(tail -1 "$out/data.dat" 2>/dev/null | awk '{print $1+0}')
		if [ "${have:-0}" -ge "$target" ]; then
			echo "  SKIP T=$T: already at $have moves, target $target."
			return 1
		fi
		flag="--resume"
	fi
	# Belt and braces: the card is shared and fills between pairs, so check again here.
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

if [ "$DO_1" = 1 ]; then
	echo; echo "===== PART 1: T = 2 to 300000, then T = 1.5 and T = 1"
	pids=()
	for spec in "${CHAINS[@]}"; do
		set -- $spec
		if launch "$1" "$2" "$3"; then
			pids+=("$LAUNCHED_PID")
			sleep 20
		fi
		# Count only chains actually started, so a skip does not break the pairing.
		if [ ${#pids[@]} -ge 2 ]; then
			wait "${pids[@]}"; pids=(); echo "  pair done $(date +%H:%M)"
			gzip_all   # data.dat is gitignored: without this a mid-run push carries a stale .gz
		fi
	done
	if [ ${#pids[@]} -gt 0 ]; then
		wait "${pids[@]}"; echo "  last job done $(date +%H:%M)"; gzip_all
	fi
fi

echo; echo "== results"
for spec in "${CHAINS[@]}"; do
	set -- $spec
	out="pten1d5r_study/alt_ref/T$1/chain0"
	if [ -f "$out/data.dat" ]; then
		echo "T=$1  $(tail -1 "$out/data.dat" | awk '{print "move "$1}')  $(head -1 "$out/start.txt")"
	else
		echo "T=$1  no data"
	fi
done
echo
echo "Then, on this machine:"
echo "  python hot_sweep.py rhat --T 1 1.5 2"
echo "  python plot_sweep.py          # convergence_pairs.png gains the three cold rows"
echo "  git add -A pten1d5r_study/alt_ref pten1d5r_study/alt_start && git commit -m 'cold starts' && git push"
date
