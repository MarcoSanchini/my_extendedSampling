# Temperatures with a single chain

These ran one chain only, so there is no second start to compute R-hat against and
the only evidence of equilibrium is the chain's own plateau test -- which a frozen
chain also passes. They are therefore kept out of the figures in the folder above, so
that every temperature in those is one where R-hat across two starts was computed.

- `T2.5`  T = 2.5, ladder, plateau test passed
- `T7`  T = 7, ladder, plateau test passed

To bring one into the main set, run a homologue-started partner at that temperature
(`hot_sweep.py`/`run_nsites.py --start pten1d5r_study/alt_start/start_homolog.txt`) and re-plot.
