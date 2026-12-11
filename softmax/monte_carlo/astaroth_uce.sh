#!/usr/bin/env bash
# Sampling with the STRUCTURE-LOGIT CROSS-ENTROPY instead of the attention-map distance.
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo
#   git pull
#   nohup bash astaroth_uce.sh > astaroth_uce.log 2>&1 &
#   tail -f astaroth_uce.log
#
# WHY. U_ce separates natural homologues from random mutants inside the folded band, where
# U_am is at chance (AUC 0.75-0.90 against 0.64-0.78 at Hd 0-80, docs/uam_dilemma.tex sec:uce),
# and it puts the homologues only 1.7-6.0x above the ensemble's own excess instead of
# 3.3-28.5x. But that was measured on frames drawn under U_am, which is the wrong null: the
# typicality test can only be applied to an energy by SAMPLING WITH IT. This script does that.
#
#   PART A  pilot, ~20 min: 8 short chains that measure acceptance, cost per move and how fast
#           the chain leaves the reference, at lambda_am = 0, lambda_ce = 1e3, over a range of
#           T -- plus two dt variants and one U_am chain of the same length as the baseline.
#           Then uce_pilot_report.py prints the table and suggests a production T.
#   PART B  production, off until you pass PROD_T: two chains at that T, one from the reference
#           and one from the Drosophila homologue at Hd 175, so the pair gives the equilibrium
#           verdict (z on <U>, R-hat) and the homologue's own behaviour under U_ce.
#   PART C  frames -> GPU score -> the typicality test of the 127 naturals against THIS
#           ensemble. Runs automatically after Part B.
#
# lambda_ce = 1e3 is the scale at which one substitution costs about what it costs under U_am
# (median dU_ce 0.032 nats against dU_am ~32), so the T values mean roughly what they mean on
# the existing ladder. LAM_CE overrides it.
#
# Safe to stop and re-launch: a pilot chain already at its target is skipped, Part B resumes in
# place. Kill with:  pkill -f astaroth_uce.sh ; pkill -f run_nsites.py
set -u
cd "$(dirname "$(readlink -f "$0")")"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REF=pten_1d5r
LAM_CE=${LAM_CE:-1000}
PILOT_T=${PILOT_T:-"2 4 8 16 32"}
DT_FACTORS=${DT_FACTORS:-"0.3 3"}       # extra dt variants, all at PILOT_DT_T ("" for none)
UAM_BASELINE=${UAM_BASELINE:-1}         # 0 skips the U_am chain of the same length
PILOT_DT_T=${PILOT_DT_T:-8}
PILOT_MOVES=${PILOT_MOVES:-500}
PILOT_DIR=pten1d5r_study/uce_pilot
DO_A=${DO_A:-1}
PROD_T=${PROD_T:-}                      # set it to run Part B, e.g. PROD_T=8
PROD_MOVES=${PROD_MOVES:-150000}
PROD_DIR=pten1d5r_study/uce
HOMOLOG=pten1d5r_study/alt_start/start_homolog.txt   # Drosophila rhopaloa, Hd 175
NEED_MIB=${NEED_MIB:-11000}
LOG_STEP=100            # --moves must be a multiple of it; raised to 500 for Part B
STARTED=$(date +%s)

echo "== host"; hostname; date
if pgrep -af "run_nsites.py" > /dev/null && [ "${FORCE:-0}" != 1 ]; then
	echo "FATAL: a sampler is already running:"; pgrep -af "run_nsites.py"
	echo "Wait for it; nothing here is lost by waiting. FORCE=1 starts anyway (each output"
	echo "directory is still checked on its own)."
	exit 1
fi
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
if [ "${free_mib:-0}" -lt "$NEED_MIB" ]; then
	echo "FATAL: only ${free_mib} MiB free; a pair needs ${NEED_MIB}."
	nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
	exit 1
fi

# Sets LAUNCHED_PID; returns 1 if nothing started. NEVER $(launch ...): that would capture
# these echoes along with the pid, and `wait` handed text once started eight chains at once.
LAUNCHED_PID=""
launch() {  # out T moves seed lam_am lam_ce dt_factor start_file_or_dash
	local out=$1 T=$2 moves=$3 seed=$4 lam_am=$5 lam_ce=$6 dtf=$7 start=$8
	local flag="" have=0 tag
	LAUNCHED_PID=""
	tag=$(echo "$out" | tr '/' '_')
	if pgrep -af "run_nsites.py" | grep -qF -- "--out $out"; then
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
		# --resume refuses if ANY parameter differs from pars.txt, and the seed is per chain.
		seed=$(awk '$1 == "seed" {print $2}' "$out/pars.txt" | head -1)
		[ -n "$seed" ] || { echo "  SKIP $out: no seed in pars.txt."; return 1; }
		flag="--resume"
	elif [ "$start" != "-" ] && [ ! -f "$start" ]; then
		echo "  SKIP $out: start file $start is missing."; return 1
	fi
	local now_free
	now_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
	if [ "${now_free:-0}" -lt 5000 ]; then
		echo "  SKIP $out: only ${now_free} MiB free, something else is on the card."; return 1
	fi
	local start_arg=()
	[ "$start" = "-" ] || start_arg=(--start "$start")
	echo "  launch T=$T lam_am=$lam_am lam_ce=$lam_ce dtf=$dtf -> $out ($flag, seed $seed, at ${have:-0} of $moves) $(date +%H:%M)"
	nohup python -u run_nsites.py --ref "$REF" --T "$T" --moves "$moves" --seed "$seed" \
		--grad-mode one_pass --lambda-am "$lam_am" --lambda-ce "$lam_ce" --dt-factor "$dtf" \
		$flag "${start_arg[@]}" --log-step "$LOG_STEP" --print-step "$LOG_STEP" \
		--out "$out" > "uce_${tag}.log" 2>&1 &
	LAUNCHED_PID=$!
	return 0
}

if [ "$DO_A" = 1 ]; then
	[ $((PILOT_MOVES % LOG_STEP)) -eq 0 ] || { echo "FATAL: PILOT_MOVES must be a multiple of $LOG_STEP."; exit 1; }
	echo; echo "===== PART A: pilot, lambda_ce=$LAM_CE, $PILOT_MOVES moves per chain"
	seed=900
	for T in $PILOT_T; do
		seed=$((seed + 1))
		launch "$PILOT_DIR/T${T}" "$T" "$PILOT_MOVES" "$seed" 0 "$LAM_CE" 1 - && wait "$LAUNCHED_PID"
	done
	for f in $DT_FACTORS; do
		seed=$((seed + 1))
		launch "$PILOT_DIR/T${PILOT_DT_T}_dt${f}" "$PILOT_DT_T" "$PILOT_MOVES" "$seed" 0 "$LAM_CE" "$f" - \
			&& wait "$LAUNCHED_PID"
	done
	# The U_am baseline at the same length, so acceptance and s/move are compared like for like.
	if [ "$UAM_BASELINE" = 1 ]; then
		seed=$((seed + 1))
		launch "$PILOT_DIR/T${PILOT_DT_T}_uam" "$PILOT_DT_T" "$PILOT_MOVES" "$seed" 1 0 1 - && wait "$LAUNCHED_PID"
	fi
	echo; echo "===== PART A report  $(date +%H:%M)"
	python -u uce_pilot_report.py --root "$PILOT_DIR" || true
fi

if [ -z "$PROD_T" ]; then
	echo; echo "===== PART B skipped: no PROD_T. Read the table above, then"
	echo "      PROD_T=<T> DO_A=0 nohup bash astaroth_uce.sh > astaroth_uce_prod.log 2>&1 &"
	exit 0
fi

LOG_STEP=500
if [ $((PROD_MOVES % LOG_STEP)) -ne 0 ]; then
	echo "FATAL: PROD_MOVES=$PROD_MOVES is not a multiple of $LOG_STEP (data.dat is flushed at checkpoints)."
	exit 1
fi
echo; echo "===== PART B: two starts at T=$PROD_T, $PROD_MOVES moves each  $(date +%H:%M)"
pids=()
launch "$PROD_DIR/T${PROD_T}/chain0" "$PROD_T" "$PROD_MOVES" 100 0 "$LAM_CE" 1 - && pids+=("$LAUNCHED_PID")
sleep 20
launch "$PROD_DIR/T${PROD_T}/hom0" "$PROD_T" "$PROD_MOVES" 300 0 "$LAM_CE" 1 "$HOMOLOG" && pids+=("$LAUNCHED_PID")
[ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
echo "  pair done $(date +%H:%M)"
python -u compact_data.py --all "$PROD_DIR" || true

echo; echo "===== PART C: frames, score, and the typicality test against THIS ensemble  $(date +%H:%M)"
python -u energy_vs_rmsd.py frames --ref "$REF" --burn-in-frac 0.8 --per-chain 200 \
	--runs "T${PROD_T}ce=$PROD_DIR/T${PROD_T}/chain0" "T${PROD_T}ce.hom=$PROD_DIR/T${PROD_T}/hom0" \
	--out energy_rmsd/uce_frames.tsv
python -u energy_vs_rmsd.py score --ref "$REF" --frames energy_rmsd/uce_frames.tsv \
	--out energy_rmsd/uce_scores.csv --recheck-am 200
# The 127 naturals' percentile inside the U_ce ensemble at matched Hd. Under U_am it was the
# 100th in every band above Hd 20; anything that is not an extreme here is the whole point.
python -u analyse_experiments_abc.py --jobs A --energies U_ce_ref U_am \
	--sampled energy_rmsd/uce_scores.csv --out-dir energy_rmsd/uce
echo; echo "== done $(date +%H:%M); $(( ($(date +%s) - STARTED) / 60 )) min total"
