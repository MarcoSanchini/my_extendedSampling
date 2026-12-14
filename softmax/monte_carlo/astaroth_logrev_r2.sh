#!/usr/bin/env bash
# THE TOLERANCE PAIR, on the direct fit: r_0 = 2 A at T_f = 0.0018, the one test left open from
# the inverted sweep (astaroth_logquad_c.sh DO_C3). A SEPARATE FILE from astaroth_logrev.sh on
# purpose: bash reads a running script incrementally by byte offset, and the four production
# pairs are still going.
#
# WHAT IT ASKS. The naturals at Hd 154-175 read 2.0-2.3 A under the map, and the sampler only
# reaches that energy at Hd 250, i.e. 75 substitutions past them -- the typicality gap. With
# the floor at 2 A the energy is FLAT below 2 A, so the chain diffuses freely over everything
# the energy calls indistinguishable at that tolerance and is held only at the 2 A shell. Does
# the ensemble then sit at the naturals' Hd 175, or overshoot to 250? That is the whole test,
# and it is the one number that would close (or confirm) the gap.
# u_floor through the DIRECT fit: r_0 = 2 A -> U_am 3558.9 (1 A -> 943.1, 0.5 A -> 62.0).
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo && git pull && \
#     nohup bash astaroth_logrev_r2.sh > astaroth_logrev_r2.log 2>&1 &
#   tail -f astaroth_logrev_r2.log
#
# It adds TWO chains (~4.3 GB each) beside the two the sweep is running, so about 18.5 GB of
# the 24 GB card; the guard before each launch skips a chain if less than NEED_MIB is free, so
# it degrades to one chain rather than filling the card. ~6-8 h for the pair, longer while it
# shares the card.
# Kill with:  pkill -f astaroth_logrev_r2.sh ; pkill -f "logrev_r2"
set -u
cd "$(dirname "$(readlink -f "$0")")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REF=pten_1d5r
HOMOLOG=pten1d5r_study/alt_start/start_homolog.txt   # Drosophila rhopaloa, Hd 175
MAPNAME=logrev
SMOKE_T=${SMOKE_T:-0.003}
PROD_T=${PROD_T:-"0.0018"}
PROD_MOVES=${PROD_MOVES:-150000}
PROD_RFLOOR=${PROD_RFLOOR:-2.0}     # the tolerance under test
PROD_DIR=${PROD_DIR:-pten1d5r_study/logrev_r2}
DO_0=${DO_0:-0}                        # the sweep already smoke-tested this code
DO_A=${DO_A:-1}
PAR=${PAR:-2}
NEED_MIB=${NEED_MIB:-5500}
STARTED=$(date +%s)

echo "== host"; hostname; date
echo "== map $MAPNAME, grid $PROD_T, r_0 $PROD_RFLOOR A, $PROD_MOVES moves"
python -u logquad_sweep.py --map "$MAPNAME" tequiv $PROD_T

smoke() { python -u logquad_sweep.py --map "$MAPNAME" smoke "$1"; }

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
	teq=$(python -u logquad_sweep.py --map "$MAPNAME" tequiv "$T" | awk '{print $2}')
	echo "  launch T_f=$T (T_equiv $teq) start=$(basename "$start") -> $out ($flag seed $seed, at ${have:-0} of $moves) $(date +%H:%M)"
	nohup python -u run_nsites.py --ref "$REF" --T "$T" --moves "$moves" --seed "$seed" \
		--grad-mode one_pass --energy-map "$MAPNAME" --dt-T-equiv "$teq" \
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

if [ "$DO_0" = "1" ]; then
	echo; echo "===== PART 0: smoke test  $(date +%H:%M)"
	out=pten1d5r_study/logrev_smoke/T${SMOKE_T}
	rm -rf "$out"   # always fresh: it is two minutes, and it must test the current code
	launch "$out" "$SMOKE_T" 400 777 reference 100 && wait "$LAUNCHED_PID"
	if ! smoke "$out"; then
		echo "FATAL: smoke test failed; see logquad_$(echo "$out" | tr '/' '_').log"; exit 1
	fi
	python -u compact_data.py --all pten1d5r_study/logrev_smoke || true
fi

if [ "$DO_A" != "1" ]; then
	echo; echo "===== PART A skipped (DO_A=$DO_A)"; exit 0
fi
[ $((PROD_MOVES % 500)) -eq 0 ] || { echo "FATAL: PROD_MOVES must be a multiple of 500."; exit 1; }
PROD_EXTRA=""
[ "$PROD_RFLOOR" = "0" ] || PROD_EXTRA="--map-rfloor_$PROD_RFLOOR"
echo; echo "===== PART A: production at T_f = $PROD_T, $PROD_MOVES moves x 2 starts  $(date +%H:%M)"
echo "      r-floor: ${PROD_EXTRA:-none}"
jobs=()
for T in $PROD_T; do
	jobs+=("$PROD_DIR/T$T/ref|$T|$PROD_MOVES|100|reference|$PROD_EXTRA")
	jobs+=("$PROD_DIR/T$T/hom|$T|$PROD_MOVES|300|$HOMOLOG|$PROD_EXTRA")
done
# data.dat is gitignored, so a push mid-run carries nothing unless it has been compacted.
( while :; do sleep 1800; python -u compact_data.py --all "$PROD_DIR" || true; done ) >/dev/null 2>&1 &
COMPACTOR=$!
stop_compactor() { pkill -P "$COMPACTOR" 2>/dev/null; kill "$COMPACTOR" 2>/dev/null; wait "$COMPACTOR" 2>/dev/null || true; }
trap stop_compactor EXIT
run_queue 500 "${jobs[@]}"
stop_compactor
python -u compact_data.py --all "$PROD_DIR" || true
echo; echo "===== verdict  $(date +%H:%M)"
python -u logquad_sweep.py --map "$MAPNAME" pilot "$PROD_DIR" || true
python -u logquad_sweep.py --map "$MAPNAME" verdict "$PROD_DIR" || true
echo; echo "== done $(date +%H:%M); $(( ($(date +%s) - STARTED) / 60 )) min total"
