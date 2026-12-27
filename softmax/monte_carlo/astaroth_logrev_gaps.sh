#!/usr/bin/env bash
# The sweep RE-RUN on the direct fit r(U_am), after Marco's question of 2026-12-14
# (docs/logquad_energy.tex 2.1): the energy is the predicted deviation, so the fit must be the
# one that minimises the error in r, not in U_am. Same physics, better calibration, and no
# upper cap: the direct fit is monotone above U_am = 35, where the inverted forward fit ends at
# r = 33 A and had to be continued linearly -- exactly where the fold breaks.
#
#   STOP THE OLD RUNS FIRST (they are on the other curve):
#     pkill -f astaroth_logquad_c.sh ; pkill -f astaroth_logquad.sh
#     pkill -f "energy-map logquad" ; sleep 5 ; nvidia-smi
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo && git pull
#   nohup bash astaroth_logrev.sh > astaroth_logrev.log 2>&1 &
#   tail -f astaroth_logrev.log
#
#   PART 0  smoke test, ~2 min, NO floor so that the logged U must equal g(U_am) on every row
#           with g's own turnover as the only clamp. The script STOPS if it does not.
#   PART A  production: two chains at each T_f, from the reference (seed 100) and from the
#           Drosophila homologue at Hd 175 (seed 300), PROD_MOVES each, r_0 = 1 A throughout,
#           then logquad_sweep.py --map logrev verdict.
#
# THE GRID, from the recomputed dictionary (logquad_sweep.py --map logrev tequiv):
#   T_f 0.0018 -> T_am 3.5 | 0.0057 -> 16 | 0.146 -> 500 | 0.206 -> 700.
# The two hot values are the ones that moved: under the inverted fit T_am 700 read 0.35 and
# T_am 1000 read 3.5, a factor-30 stretch that was an artefact of the cap. The cold half is
# within 15% of the old grid, so T_f 0.0018 is comparable with the 0.0019 pair already run.
#
# NO FLOOR by default (Marco chose this on 2026-12-14). The r-floor existed to escape the
# cusp of the INVERTED fit, which had f' -> infinity at the reference; the direct fit has a
# minimum with slope ZERO at U_am = 35.1 (r = 0.489 A), so the reference-started chain accepts
# 0.635 of the 6156 single mutations at T_f = 0.0018 with no floor at all. PROD_RFLOOR is
# therefore a deliberate tolerance now, not a fix; set it when that is what you want to study.
#
# Everything else is unchanged from astaroth_logquad.sh: --dt-T-equiv sets the proposal to the
# one a U_am chain at the equivalent temperature would make, the per-directory guard skips a
# chain something else is writing, the memory guard runs before EVERY launch, and a chain at
# its target is skipped while a shorter one is resumed.
# Kill with:  pkill -f astaroth_logrev.sh ; pkill -f "energy-map logrev"
set -u
cd "$(dirname "$(readlink -f "$0")")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REF=pten_1d5r
HOMOLOG=${HOMOLOG:-pten1d5r_study/alt_start/start_homolog.txt}   # Drosophila rhopaloa, Hd 175
# At a COLD target the Hd-175 start is the wrong second start -- it has to cross the whole
# way in. start_near63.txt (Electrophorus, Hd 63) or start_near117.txt brackets a target of
# Hd 20-50 from above at a fraction of the cost.
MAPNAME=logrev
SMOKE_T=${SMOKE_T:-0.003}
PROD_T=${PROD_T:-"0.0018 0.0057 0.146 0.206"}
PROD_MOVES=${PROD_MOVES:-150000}
PROD_RFLOOR=${PROD_RFLOOR:-0}          # tolerance in angstroms; 0 = none, the default here
PROD_DIR=${PROD_DIR:-pten1d5r_study/logrev}
# A GROUP prefix on the temperature directory ("ast_T0.001"), so a second pair at a
# temperature another machine already has keeps its own history instead of colliding with it
# in the repo. logquad_sweep.runs() reads the part before the T as the group and keeps the two
# apart in the same verdict table.
PROD_GROUP=${PROD_GROUP:-}
DO_0=${DO_0:-1}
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

# PART Q, the quench test (2026-12-27): several chains at ONE cold T_f, each from a
# DIFFERENT equilibrated frame of a warmer ensemble. At T_f 0.0009 the Electrophorus-started
# chain plateaued 11 substitutions above its partner, locked into S223C/G224R/P225N/T226E/
# F232Y, which no equilibrated ensemble at 0.001 or 0.0012 ever visits. This measures how
# often that happens: each chain either lands on the reference chain's value or finds a trap
# of its own, and the count is the ergodicity statement.
#   QUENCH_T=0.0009 QUENCH_MOVES=300000 DO_0=0 DO_A=0 bash astaroth_logrev.sh
QUENCH_T=${QUENCH_T:-}
QUENCH_MOVES=${QUENCH_MOVES:-300000}
QUENCH_STARTS=${QUENCH_STARTS:-"pten1d5r_study/alt_start/start_T0.0012_f1.txt pten1d5r_study/alt_start/start_T0.0012_f2.txt pten1d5r_study/alt_start/start_T0.0012_f3.txt"}
if [ -n "$QUENCH_T" ]; then
	[ $((QUENCH_MOVES % 500)) -eq 0 ] || { echo "FATAL: QUENCH_MOVES must be a multiple of 500."; exit 1; }
	echo; echo "===== PART Q: quench at T_f = $QUENCH_T, $QUENCH_MOVES moves  $(date +%H:%M)"
	qjobs=(); i=0
	for st in $QUENCH_STARTS; do
		i=$((i + 1))
		if [ ! -f "$st" ]; then echo "FATAL: no start file $st"; exit 1; fi
		qjobs+=("$PROD_DIR/quench_T$QUENCH_T/q$i|$QUENCH_T|$QUENCH_MOVES|$((400 + i))|$st|")
	done
	( while :; do sleep 1800; python -u compact_data.py --all "$PROD_DIR" || true; done ) >/dev/null 2>&1 &
	QCOMP=$!
	trap 'pkill -P "$QCOMP" 2>/dev/null; kill "$QCOMP" 2>/dev/null' EXIT
	run_queue 500 "${qjobs[@]}"
	pkill -P "$QCOMP" 2>/dev/null; kill "$QCOMP" 2>/dev/null; trap - EXIT
	python -u compact_data.py --all "$PROD_DIR" || true
	echo; echo "===== quench verdict  $(date +%H:%M)"
	python -u logquad_sweep.py --map "$MAPNAME" pilot "$PROD_DIR" || true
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
	jobs+=("$PROD_DIR/${PROD_GROUP}T$T/ref|$T|$PROD_MOVES|100|reference|$PROD_EXTRA")
	jobs+=("$PROD_DIR/${PROD_GROUP}T$T/hom|$T|$PROD_MOVES|300|$HOMOLOG|$PROD_EXTRA")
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
