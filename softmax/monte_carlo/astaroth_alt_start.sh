#!/usr/bin/env bash
# The low-temperature equilibrium test: T = 3 and T = 4 started from a distant natural PTEN.
#
#   cd ~/my_project/extendedSampling/softmax/monte_carlo
#   nohup bash astaroth_alt_start.sh > astaroth_alt_start.log 2>&1 &
#
# It queues itself. Launch it NOW, while the hot sweep is still running and colleagues are
# on the card: it waits for hot_sweep.py to exit and for the GPU to have room, then starts.
# Nothing is lost if the sweep runs all night.
#
# WHY THESE CHAINS. The supervisor asked for the high-T two-start test at low T as well.
# A uniform random second start is useless there (acceptance 0.004-0.06, a frozen glass), so
# the second start is a natural PTEN far in Hamming distance that folds to the same
# structure: Drosophila rhopaloa, Hd 175 of 324, decoding at 2.83 A / TM 0.90 / pLDDT 81
# against the reference's own 1.98 / 0.94 / 88.8. Mined and chosen by alt_start.py; the
# sequence is pten1d5r_study/alt_start/start_homolog.txt.
#
# Its U_am is 5736, which is where the sampler's own ensemble sits at T = 64. So the start
# is folded but far UPHILL of the low-T branch, and these chains relax DOWNWARD -- the easy
# direction in Metropolis, unlike the random starts that had to climb and never did.
#
# WHAT COUNTS AS SUCCESS. The reference-started ladder chains give, over their own post-t_eq
# windows: T = 3  <U> 667, Hd 130;  T = 4  <U> 993, Hd 167. These chains meeting those from
# above is the equilibrium proof. If they stall well above, the reachability wall reaches up
# to T = 3-4, which is itself the answer.
#
# WHY T = 3 AND 4. T = 3 is the lowest temperature where the chain can travel (acceptance
# 0.092) and the gap between start and target is largest: the start is 209 away from the
# T = 3 ensemble, whose own internal spread is 156. T = 4 is the ladder's slowest
# equilibration (t_eq 220000 from the reference), so it is the one most worth a second
# opinion. T = 2 comes next if these two land, and is deliberately not bought blind.
#
# COST. Two concurrent 324-aa chains on astaroth run at 0.1516-0.1912 s/move each, so
# 150000 moves apiece is 6.3-8.0 h for the pair. Treat that as a range: the same script
# shape took 11.4 h one week and 14.4 h the next, and the card is shared today.
#
# NO --resume HERE. These are new directories. Without --resume the sampler clears its
# output directory and starts over, which is what we want the first time and a disaster the
# second: if a chain dies and you want to continue it, re-launch the IDENTICAL command with
# --resume added.
set -u
cd "$(dirname "$(readlink -f "$0")")"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

START=pten1d5r_study/alt_start/start_homolog.txt
MOVES=${MOVES:-150000}
SEED=${SEED:-300}                 # not the ladder's 100/101, nor T8/T16's 200/201
NEED_MIB=${NEED_MIB:-11000}       # two PTEN chains, about 8.7 GB allocated plus context
POLL=${POLL:-300}                 # seconds between checks while waiting
MAX_WAIT_H=${MAX_WAIT_H:-36}      # give up waiting after this long, rather than hang forever

echo "== host"; hostname; date
[ -f "$START" ] || { echo "FATAL: $START is missing. Run: python alt_start.py report"; exit 1; }
echo "== start sequence"; head -1 "$START"

# 1. Wait for the hot sweep to finish. It launches run_nsites.py itself, so waiting on the
#    sweep rather than on the GPU avoids starting between two of its rounds.
deadline=$(( $(date +%s) + MAX_WAIT_H * 3600 ))
while pgrep -u "$USER" -f "hot_sweep.py run" > /dev/null; do
	echo "$(date +%H:%M) waiting: hot_sweep.py is still running"
	if [ "$(date +%s)" -gt "$deadline" ]; then
		echo "FATAL: still waiting after ${MAX_WAIT_H} h. Nothing started."; exit 1
	fi
	sleep "$POLL"
done
echo "$(date +%H:%M) hot_sweep.py is not running"

# 2. Wait for room on the card. Colleagues' jobs come and go, so this is a separate wait:
#    the sweep can be over while the GPU is still full.
while :; do
	free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
	[ "${free_mib:-0}" -ge "$NEED_MIB" ] && break
	echo "$(date +%H:%M) waiting: ${free_mib} MiB free, need ${NEED_MIB}"
	nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
	if [ "$(date +%s)" -gt "$deadline" ]; then
		echo "FATAL: still waiting after ${MAX_WAIT_H} h. Nothing started."; exit 1
	fi
	sleep "$POLL"
done
echo "$(date +%H:%M) ${free_mib} MiB free, starting"
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv

# 3. Refuse to overwrite. Without --resume the sampler CLEARS the directory it is given.
for T in 3 4; do
	OUT=pten1d5r_study/alt_ref/T$T/chain0
	if [ -e "$OUT/pars.txt" ]; then
		echo "FATAL: $OUT already holds a run. Add --resume by hand to continue it, or move"
		echo "       it aside. Nothing started."; exit 1
	fi
done

pids=()
for T in 3 4; do
	OUT=pten1d5r_study/alt_ref/T$T/chain0
	mkdir -p "$OUT"
	echo "== launch T=$T -> $OUT"
	nohup python -u run_nsites.py --ref pten_1d5r --T "$T" --moves "$MOVES" --seed "$SEED" \
		--grad-mode one_pass --start "$START" --log-step 500 --print-step 5000 \
		--out "$OUT" > "alt_T${T}.log" 2>&1 &
	pids+=($!)
	sleep 20        # stagger the two model loads so they do not peak together
done

# start.txt is written at setup, well before the first move: check it early rather than
# discovering at the end that a chain started from the reference.
sleep 120
for T in 3 4; do
	echo "== pten1d5r_study/alt_ref/T$T/chain0/start.txt"
	cat "pten1d5r_study/alt_ref/T$T/chain0/start.txt" 2>/dev/null || echo "  not written yet"
done

wait "${pids[@]}"
date

# run_info.txt only exists once a chain finishes; it carries ref, seed, wall time and peak
# memory, and is the check that catches a wrong --ref.
for T in 3 4; do
	echo "== pten1d5r_study/alt_ref/T$T/chain0/run_info.txt"
	cat "pten1d5r_study/alt_ref/T$T/chain0/run_info.txt" 2>/dev/null || echo "  MISSING: the chain did not finish"
	gzip -kf "pten1d5r_study/alt_ref/T$T/chain0/data.dat" 2>/dev/null
done

echo
echo "Done. data.dat is gitignored and pushed as data.dat.gz, already written above."
echo "  git add -A softmax/monte_carlo/pten1d5r_study/alt_ref && git commit -m 'alt-start T3 and T4' && git push"
