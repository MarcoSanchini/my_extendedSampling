# pten1d5r_study -- what is on disk, and what is pushed

Every chain lives in its own directory, `<branch>/T<temperature>/chain<n>`:

| branch | what it holds |
|---|---|
| `equil_ref/` | the reference-started ladder at T = 1, 1.5, 2, 4, 8, 16 |
| `equil/` | the older ladder (reference starts at T = 3, 5, 6; random starts elsewhere) |
| `warm/` | chains started from another chain's checkpoint (T = 2.5, 7) |
| `alt_ref/` | the homologue-started partners -- the overdispersed second start |
| `hot/` | the unfolding sweep, T >= 24, plus `hot/plots/` (every figure and CSV) |

A chain's own start is in its `start.txt`, never in the directory name:
`plot_sweep.py` and `hot_sweep.py` read it from there.

## The trajectory files

| file | tracked? | what it is |
|---|---|---|
| `data.dat` | no (gitignored) | one row per PROPOSED move: the live file, written by `run_nsites.py`, needed by `--resume` |
| `data_acc.dat.gz` | **yes** | the accepted rows only -- what the repository carries |
| `wall.dat` | yes | wall-clock seconds per logged move |
| `pars.txt`, `run_info.txt`, `start.txt` | yes | parameters, provenance, starting sequence |
| `eprot/*.pt` | no (gitignored) | ESM3 checkpoints, needed by `--resume` |

`data.dat.gz` -- the whole file, gzipped -- is **no longer tracked**. At 10^6 moves
it is 59 MB, past GitHub's 50 MB warning and approaching its 100 MB hard limit, and
gzip does not delta-compress, so every resume pushed another whole 40-60 MB blob;
that is what took `.git` to 1.8 GB.

The accepted-rows file loses nothing we compute. 95-99% of the proposals at T <= 2
are rejected, and a rejected row repeats the current `U` and `Hd_to_ref` unchanged,
so forward-filling the kept rows reproduces the per-move U, Hd and acceptance
series **exactly** -- `analyze_nsites.expand_compact()` does that on read, and
`compact_data.py --verify` checks it chain by chain (all four series identical, and
the same MSER cut, tau_U, means and replayed sequences). Across the 62 chains here
it is 755 MB -> 142 MB.

What it does drop is the `dU`, `log_a_*`, `log_ratio`, `time` and proposed
`site`/`cur_aa`/`proposed_aa` of the **rejected** proposals. Nothing in
`hot_sweep.py`, `plot_sweep.py`, `pten_k_sites.py`, `energy_vs_rmsd.py` or
`analyze_nsites.py` uses them. The two readers that do -- `summarize_sweep.py`'s
mean dU over all moves and `plot_run.py`'s dU/log_ratio panels -- run on the
machine that produced the chain, where `data.dat` is still there and still wins in
`analyze_nsites.data_file()`.

### After every run or resume

```bash
cd ~/my_project/extendedSampling/softmax/monte_carlo
python compact_data.py --all pten1d5r_study        # refresh data_acc.dat.gz
```

It skips any chain whose `data_acc.dat.gz` is already newer than its `data.dat`,
so it is cheap to re-run; `--force` rewrites anyway. `data_file()` prints a NOTE
when the compact file is older than `data.dat`, i.e. when a push would be stale.
