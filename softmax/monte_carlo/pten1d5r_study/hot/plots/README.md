# What each figure in this folder shows

Everything here is written by `plot_sweep.py` (run it from `softmax/monte_carlo`). The long
version of the method -- MSER, Geweke, the random-start failure, the two branches -- is in
`softmax/docs/pten_equilibrium.md`; this file is just the key to the pictures.

## How to read "equilibrium" in these figures

Two different tests are used, and they are not equally strong.

- **R-hat across two starts (Gelman-Rubin 1992), threshold 1.05.** This is the real test.
  It compares a chain started from the human reference, which climbs in U, with one started
  from the *Drosophila rhopaloa* homologue 175 substitutions away, which falls in U. Chains
  that start on opposite sides of the target and end up with the same distribution of U have
  forgotten where they began. R-hat is computed on **U**, not on Hd, because Hd saturates near
  308/324 above the transition and then agrees for trivial reasons.
- **The single-chain plateau test**, used only where no second start exists: MSER truncation
  (White 1997), a Geweke |z| < 2 between the first 10% and the last 50%, and at least
  max(1000, 20 tau_U) moves past the plateau. It is the fallback and it is weaker, because a
  frozen chain that has gone nowhere also passes it.

**Every temperature drawn in the figures in this folder has at least two chains**, so an R-hat
exists for it. Temperatures that ran a single chain are excluded and re-drawn under
`single_chain/`, with the reason in that folder's README. The per-temperature verdict is in
**`equilibrium_status.csv`**: number of chains, which starts ran, R-hat for ref+hom (the one to
quote), ref+ref and ref+rnd, the common chain length it was computed on, and whether the
temperature is in the main figures.

Colours are fixed throughout: **blue = reference start, aqua dash-dot = homologue start,
orange dashed = random start**, with temperature on a single blue ramp (light = cold).

## The figures

**`convergence_pairs.png`** -- the equilibrium evidence, one row per temperature above 1.5,
two panels per row (U on a log axis, Hd to the reference). The reference-started chain and the
homologue-started chain are superposed, further reference seeds drawn faint, and each chain's
own plateau shaded. The row title carries `R-hat(ref, hom)`, the common length it used, and
PASS or "not yet". This is the figure to put in front of the supervisor: the two traces
approach from opposite sides and lie on top of each other where the temperature is converged.

**`alt_convergence.png`** -- the homologue-started chains alone, U and Hd against move, with
the reference chain's equilibrium level at that temperature as a dotted rule in the same
colour. It needs no structure decode, so it can be looked at while runs are still going; it
answers "has the chain arrived yet" at a glance.

**`sweep_traces.png`** -- the hot sweep against time: U (log), Hd, and acceptance, rolling
means, one line per temperature, with a dot where the plateau test puts equilibrium.
**Reference-started chains only.** The random-started chains used to be overlaid as dashed
lines and made the figure unreadable: below T = 64 they are frozen (acceptance 0.004-0.03,
only tens to hundreds of accepted moves in a whole window) and above it they sit on a separate
branch that does not meet the reference branch until T = 1000, so there was nothing to compare
line by line. They are still in `vs_T.png`, `hd_distributions.png` and their own per-chain
figures, where contrasting the two branches is the point.

**`sweep_decoded_vs_time.png`** -- the same chains after the ESM3 structure decode: CA RMSD to
1D5R, TM, mean pLDDT and Rg over the CA atoms, against move. Dashed grey is the reference
sequence's own decode (1.98 A, TM 0.94, pLDDT 88.8), dotted grey a uniform random sequence.
Reference-started chains only, for the reason above.

**`vs_T.png`** -- the summary across the whole ladder, T = 1 to 1000, eight panels: `<U>`,
`<Hd>`, Var(U)/T^2, acceptance, then the four decoded quantities as median and interquartile
range of the equilibrium frames. Both branches are drawn here (filled circles = reference
start, hollow squares = random start, x = a chain whose single-chain plateau test did not
pass). The grey band at T = 16 is where the method of judging equilibrium changes.
This is where the unfolding transition is read off: smooth erosion to T = 500 and then a
cliff at T = 1000 (TM 0.63 -> 0.25, RMSD 6.3 -> 16.4 A).

**`hd_distributions.png`** -- the protein-G p(q) plot as a distance. One row per temperature.
Left: the distribution of Hd to the reference over every equilibrium move. Right: the pairwise
Hamming distance between 200 evenly spaced equilibrium sequences from each chain, which is the
width of the ensemble itself rather than its distance from one point. The dotted vertical line
is 95% of 324, where two unrelated sequences sit.

A temperature's label is **red when equilibrium is not demonstrated there**, with the reason
printed under it. The rule (`row_verdict` in plot_sweep.py) is that every chain drawn at that
temperature must pass its own plateau test AND some cross-start comparison there must pass
R-hat < 1.05. That leaves the same eight black temperatures as the atlas figures: T = 3, 4, 6,
8, 16, 24, 32, 48.

**Expect the two starts to disagree above T = 48, and read that as the result rather than as a
fault in the figure.** The reference-started and random-started chains are drawn in one row,
but nothing forces them together: R-hat between them is 33 to 62 from T = 96 to T = 500 and the
gap in ⟨U⟩ runs 23,000 to 43,000, which is 12 to 288 standard errors. The two branches coexist
and only meet at T = 1000. Each chain passing its own plateau test means each has stopped
drifting, not that they have found the same distribution.

**`hd_distributions_reference.png`** -- the same figure with the random-started chains left
out. This is the one to read when the question is what the reference branch looks like, rather
than whether the two branches meet. The red labels mean the same thing, so most rows above
T = 48 stay red: the reference branch up there is metastable, and its distribution is an upper
bound on how folded the equilibrium ensemble is.

**`basin_test.png`** (+ `basin_test.csv`) -- does agreement in ENERGY mean agreement in
SEQUENCE SPACE? R-hat is computed on U, a scalar projection of a 324-dimensional state, so two
chains could in principle agree in U while sitting in different basins of equal energy: a pass
is necessary, not sufficient. This figure tests it directly and needs no new sampling. For each
temperature with both a reference-started and a homologue-started chain it compares the
pairwise Hamming distances WITHIN a chain against those BETWEEN the two chains; if both sample
the same distribution the two histograms coincide. The reported number is the gap between the
two medians in units of the within distribution's standard deviation.

Result, 4 December, at 200 sequences per chain: the excess is **+0.04 to +0.17 sd at every
temperature that passes R-hat** (3, 4, 6, 8, 16, 24, 32, 48), so the energy agreement is backed
by sequence-space agreement. The two temperatures that fail R-hat are also the two with a real
excess: **T = 1 at +1.07 sd** (within 35, between 49) and **T = 2 at +0.39** (110 against 115).
The dashed histogram is the positive control -- the same statistic against the random-started
chain, which R-hat says is on a different branch -- reading +1.82 sd at T = 16 against +0.06
for the homologue, but only +0.72 at T = 32 and +0.59 at T = 64: Hamming saturates up there,
so the test loses power exactly where the ensembles approach 95% mutual difference. It is
decisive at T <= 16 and weak above it.

**Compare runs only at the same `--n-seq`.** The statistic is normalised by the within
distribution's standard deviation, and that grows as more of the tail is sampled: the same
chains gave +0.56 at T = 2 and a +3.34 control at T = 16 with 60 sequences, against +0.39 and
+1.82 with 200. The ordering of temperatures is stable; the absolute numbers are not.

**`vs_T_reference.png`** -- `vs_T.png` with the random-started branch dropped.

**`hamming/T<T>.png`** -- one figure per temperature, from the reference-started chain's
equilibrium window alone: the same two quantities as the ridge figure, but drawn as ordinary
histograms with the median marked, so a single temperature can be read off exactly rather than
compared by eye against its neighbours. The x axis is fixed at 0-324 in every figure so they
can be flicked through. The title turns red, and says why, when equilibrium at that
temperature is not demonstrated.

**`chains/<label>.png`** -- one figure per chain, protein-G style: the raw series thin, the
cumulative mean, and the rolling mean, for U, Hd and acceptance, plus the decoded quantities
where frames exist. The orange vertical line is where equilibrium is taken to start, and the
title says which test put it there.

## The tables

- **`equilibrium_status.csv`** -- the per-temperature verdict described above.
- **`vs_T_chains.csv`** -- per chain at equilibrium: `<U>`, `<Hd>`, acceptance, Var(U)/T^2 and
  the number of equilibrium moves.
- **`vs_T_decoded_medians.csv`** -- median decoded RMSD, TM, pLDDT and Rg per temperature and
  branch.

## Caveats worth keeping in mind

- A chain label ending `.rnd` is a uniform-random start, `.hom` the Drosophila homologue,
  `.ref` or a bare `T<n>` the human reference; `.c1` is a second reference seed.
- Below T = 1.5 no homologue chain is run at all. At acceptance 0.010-0.027 a chain starting
  175 substitutions away cannot cross the distance in any affordable number of moves, and at
  T = 1 roughly 222 of 324 sites never move. That is a reachability wall, not a sample-size
  problem, and no amount of time changes it.
- `data.dat` is gitignored and only `data.dat.gz` is pushed, so a figure made from a freshly
  pulled repository shows the chain as long as its last gzip, not as long as it really is.
