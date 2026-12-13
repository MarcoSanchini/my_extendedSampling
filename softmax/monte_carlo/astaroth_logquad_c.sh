#!/usr/bin/env bash
# FOLLOW-UP to astaroth_logquad.sh, after the 2026-12-13 production read (doc section 7.4-7.5).
# A SEPARATE FILE on purpose: bash reads a running script incrementally by byte offset, so a
# git pull that rewrites astaroth_logquad.sh while its T_f=0.35 chains are still going would
# corrupt the rest of that run.
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo && git pull
#   nohup bash astaroth_logquad_c.sh > astaroth_logquad_c.log 2>&1 &
#
#   PART C1  the GPU score pass, ~15 min. 800 frames (100 per chain, last 20% of each of the
#            eight production chains) already written to energy_rmsd/logquad_frames.tsv in the
#            cloud. It answers the one question the sampler cannot: <U> is a PREDICTED
#            deviation -- is it the deviation ESM3 actually decodes, at 1, 1.8 and 8 A?
#   PART C2  extend the cold pair (T_f 0.0019, both starts) from 150k to C2_MOVES (500k).
#            It is the only temperature that did not pass: z -3.3 on a 0.044 A gap, with the
#            basin test at +0.24 s.d. saying the two chains are in the SAME region of sequence
#            space. tau_U is ~8900 there, so 150k moves is 17 correlation times; T_am=2 on the
#            U_am ladder took 768k. ~11 h each, two at a time.
#   PART C3  (DO_C3=1) the r_0 = 2 A pair: the naturals read 2.0-2.3 A under this energy, and
#            at r_0 = 1 A the sampler reaches that energy only at Hd 250, seventy-five
#            substitutions beyond them. Does a 2 A tolerance sit at their Hamming distance or
#            overshoot it? Two chains at T_f 0.0019, C3_MOVES (150k) each.
#
# It waits for anything already sampling to finish, so it is safe to launch while the T_f=0.35
# chains of astaroth_logquad.sh are still running.
# Safe to stop and re-launch: a chain at its target is skipped, a shorter one is resumed.
# Kill with:  pkill -f astaroth_logquad_c.sh ; pkill -f "energy-map logquad"
set -u
cd "$(dirname "$(readlink -f "$0")")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REF=pten_1d5r
HOMOLOG=pten1d5r_study/alt_start/start_homolog.txt   # Drosophila rhopaloa, Hd 175
PROD_DIR=pten1d5r_study/logquad
FRAMES=energy_rmsd/logquad_frames.tsv
SCORES=energy_rmsd/logquad_scores.csv
C2_MOVES=${C2_MOVES:-500000}
C3_T=${C3_T:-0.0019}
C3_MOVES=${C3_MOVES:-150000}
C3_DIR=pten1d5r_study/logquad_r2
DO_C1=${DO_C1:-1}
DO_C2=${DO_C2:-1}
DO_C3=${DO_C3:-0}
PAR=${PAR:-2}
NEED_MIB=${NEED_MIB:-5500}
STARTED=$(date +%s)

echo "== host"; hostname; date

wait_for_idle() {  # do not fight the chains that are already on the card
	local n
	while :; do
		n=$(pgrep -cf "run_nsites.py" || true)
		[ "${n:-0}" -eq 0 ] && break
		echo "  waiting: $n sampler(s) still running  $(date +%H:%M)"; sleep 300
	done
}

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

if [ "$DO_C1" = "1" ]; then
	echo; echo "===== PART C1: GPU score pass on $FRAMES  $(date +%H:%M)"
	if [ ! -f "$FRAMES" ]; then
		echo "  FATAL: $FRAMES is missing -- git pull first."; exit 1
	fi
	wait_for_idle
	# --recheck-am 200: these frames were sampled under the MAPPED energy, so data.dat's U is
	# f(U_am), not U_am; recompute U_am on a fifth of them rather than trust a column that is
	# not there.
	python -u energy_vs_rmsd.py score --ref "$REF" --frames "$FRAMES" --out "$SCORES" \
		--recheck-am 200 2>&1 | tail -40
	echo "  -> $SCORES  $(date +%H:%M)"
fi

jobs=()
if [ "$DO_C2" = "1" ]; then
	[ $((C2_MOVES % 500)) -eq 0 ] || { echo "FATAL: C2_MOVES must be a multiple of 500."; exit 1; }
	echo; echo "===== PART C2: cold pair T_f 0.0019 -> $C2_MOVES moves  $(date +%H:%M)"
	jobs+=("$PROD_DIR/T0.0019/ref|0.0019|$C2_MOVES|100|reference|--map-rfloor_1.0")
	jobs+=("$PROD_DIR/T0.0019/hom|0.0019|$C2_MOVES|300|$HOMOLOG|--map-rfloor_1.0")
fi
if [ "$DO_C3" = "1" ]; then
	[ $((C3_MOVES % 500)) -eq 0 ] || { echo "FATAL: C3_MOVES must be a multiple of 500."; exit 1; }
	echo; echo "===== PART C3: r_0 = 2 A at T_f $C3_T, $C3_MOVES moves  $(date +%H:%M)"
	jobs+=("$C3_DIR/T$C3_T/ref|$C3_T|$C3_MOVES|100|reference|--map-rfloor_2.0")
	jobs+=("$C3_DIR/T$C3_T/hom|$C3_T|$C3_MOVES|300|$HOMOLOG|--map-rfloor_2.0")
fi

if [ "${#jobs[@]}" -gt 0 ]; then
	wait_for_idle
	# data.dat is gitignored, so a mid-run push carries nothing unless it has been compacted.
	( while :; do sleep 1800
		python -u compact_data.py --all "$PROD_DIR" || true
		[ -d "$C3_DIR" ] && python -u compact_data.py --all "$C3_DIR" || true
	done ) >/dev/null 2>&1 &
	COMPACTOR=$!
	# kill the sleep too, or it keeps the script's stdout open when it is piped
	stop_compactor() { pkill -P "$COMPACTOR" 2>/dev/null; kill "$COMPACTOR" 2>/dev/null; wait "$COMPACTOR" 2>/dev/null || true; }
	trap stop_compactor EXIT
	run_queue 500 "${jobs[@]}"
	stop_compactor
	python -u compact_data.py --all "$PROD_DIR" || true
	[ -d "$C3_DIR" ] && python -u compact_data.py --all "$C3_DIR" || true
	echo; echo "===== verdict  $(date +%H:%M)"
	python -u logquad_sweep.py verdict "$PROD_DIR" || true
	[ -d "$C3_DIR" ] && python -u logquad_sweep.py pilot "$C3_DIR" || true
fi

echo; echo "== done $(date +%H:%M); $(( ($(date +%s) - STARTED) / 60 )) min total"
