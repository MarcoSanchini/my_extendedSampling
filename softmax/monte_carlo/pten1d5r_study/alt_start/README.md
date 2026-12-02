# The second starting sequence, and why it is this one

The low-temperature chains needed a start that is **far from the human reference in sequence
but on the same fold**, so that R-hat between it and a reference-started chain is a real test
of equilibrium rather than two chains agreeing because they began in the same place. A uniform
random sequence is far enough but useless below T = 64: acceptance there is 0.004-0.03 and the
chain is frozen glass, so it never arrives and the comparison can never become a positive
result.

Candidates were mined from the repository's own alignments (`alt_start.py mine`), which are
keyed on the 1D5R query and so already 324 columns wide: 913 natural PTENs cover every column.
The shortlist keeps the most distant hit per organism, and every candidate was folded with the
same two-step ESM3 structure decode used everywhere else (`energy_vs_rmsd.py score`).

## The shortlist, all eleven folded

| accession | organism | Hd to 1D5R | CA RMSD to 1D5R | TM | pLDDT | Rg (A) | U_am |
|---|---|---|---|---|---|---|---|
| **A0A6P4EWG2** | **Drosophila rhopaloa** | **175** | **2.83 A** | **0.90** | **81.3** | **21.42** | **5736** |
| UPI001E68889C | Maniola jurtina | 169 | 2.45 | 0.91 | 84.2 | 21.48 | 4713 |
| A0A267E3T0 | Macrostomum lignano | 168 | 2.52 | 0.91 | 85.0 | 21.37 | 4577 |
| A0A6J1NAE3 | Bicyclus anynana | 168 | 2.76 | 0.89 | 84.6 | 21.56 | 4666 |
| UPI0018E58D87 | Zerene cesonia | 168 | 2.51 | 0.91 | 84.3 | 21.26 | — |
| A0A8B8HT33 | Vanessa tameamea | 167 | 2.67 | 0.90 | 86.2 | 21.63 | — |
| UPI00187D89CE | Bradysia coprophila | 167 | 2.27 | 0.93 | 85.8 | 21.62 | — |
| A0A921YZC3 | Manduca sexta | 166 | 2.45 | 0.91 | 86.9 | 21.28 | — |
| A0A1U9VYP0 | Helicoverpa armigera | 159 | 2.13 | 0.93 | 87.7 | 21.44 | — |
| UPI003B21D55D | Amphiura filiformis | 133 | 2.16 | 0.94 | 86.8 | 21.72 | — |
| A0AAW0MCM3 | Mugilogobius chulae | 109 | 2.22 | 0.93 | 87.8 | 21.84 | — |

Reference for scale: the 1D5R sequence itself decodes at **1.98 A, TM 0.94, pLDDT 88.8,
Rg 21.71 A**. U_am was recomputed only for the top candidates (`--recheck-am`), which is why
the column is partly empty; it is not needed for the choice.

## Why A0A6P4EWG2 (Drosophila rhopaloa)

1. **It is the farthest one that still folds.** Hd 175 of 324, i.e. 54% of the sites differ,
   and it is the maximum over 913 full-coverage homologues; the next is 169.
2. **It folds to the PTEN fold, not to something else.** 2.83 A and TM 0.90 against the
   crystal, against 1.98 A / 0.94 for the reference sequence itself, and pLDDT 81. Every
   candidate in the list passed the TM >= 0.7 and RMSD <= 4.0 A cut, so distance was the
   deciding criterion, not foldedness.
3. **It is outside every sampled ensemble up to T = 8.** Its distance to the chains'
   equilibrium ensembles runs 177-266, against an intra-ensemble spread of 27-271. It is
   therefore overdispersed in the Gelman-Rubin sense at exactly the temperatures that needed
   a second start.
4. **Its energy relaxes downward.** U_am = 5736, which is the sampler's own T = 64 level, so
   a chain started here falls toward equilibrium while a reference-started chain climbs toward
   it: the two transients run in opposite directions and cannot be mistaken for each other.
5. It is not a human paralogue, PTEN-L isoform or KLLN artefact, and it is non-vertebrate,
   so it carries no shared recent ancestry with the reference.

The sequence `start_homolog.txt` is what `run_nsites.py --start` consumes; its first line is a
comment carrying the same numbers, and `candidates_meta.tsv` records each hit's source
alignment and how many columns had to be patched with the reference residue (6 here).
