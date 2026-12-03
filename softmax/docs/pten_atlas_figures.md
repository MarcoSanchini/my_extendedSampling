# The PTEN atlas figures: what each one is, and how to regenerate them

Companion to `pten_atlas.tex` / `.pdf`. Every figure named here is at
`softmax/docs/figures/pten_atlas_*.png` in the repository, with a copy of the whole set and
of the PDF in `/mnt/project-files/pten_atlas/`.

All per-site figures use **UniProt numbering** of canonical PTEN (P60484, 403 aa). The
construct is UniProt 7–285 plus 310–353, 324 sites, so **286–309 is a gap in every profile**:
that loop is absent from the 1D5R crystal and is not in the construct. Sites 0 and 279 of the
construct are not native and carry no entropy.

---

## 1. Regenerating them

From `softmax/monte_carlo/`, CPU only, no GPU and no network:

```bash
python pten_atlas.py hamming     # pairwise and to-reference Hamming distributions
python pten_atlas.py figures     # all 35 PNGs into ../docs/figures/
```

`hamming` must run first, because `figures` reads the distributions it writes. Both read
tables that other scripts produce, so if the underlying numbers have changed, refresh those
first:

```bash
python pten_variants.py profiles                 # kset_profiles.tsv: variant densities, K-sets
python pten_k_sites.py compare --match-accepted 16000 --out-dir pten_natural/matched16k
python pten_k_sites.py msa                       # BFD / MGnify / UniRef100 site entropies
```

Useful options of `pten_atlas.py figures`: `--fig-dir` (default `../docs/figures`), `--dpi`
(default 190), `--var-dir`, `--nat-dir`. Of `hamming`: `--tiers`, `--pair-cap` (sequence
pairs sampled per database, default 1200), `--seed`.

To rebuild the PDF, from `softmax/docs/`:

```bash
pdflatex -interaction=nonstopmode pten_atlas.tex   # twice, for the cross-references
cp pten_atlas.pdf /mnt/project-files/pten_atlas/
```

---

## 2. Where each figure is and what it holds

### The comprehensive ones

| file | what it shows |
|---|---|
| `pten_atlas_overview_occurrences.png` | how many things each source deposits at each site: accepted sampler moves at T = 4 and 8, the effective number of amino acids in the two ortholog alignments, and the variant counts of cBioPortal, ClinVar and gnomAD |
| `pten_atlas_overview_entropy.png` | the same sites, as per-site entropy, for the sampler, the four natural tiers and the variant databases |
| `pten_atlas_overview_entropy_ksites.png` | the entropy overview again, with the sampler's 44 K-sites **by the Zambon 2024 rule** shaded, and a strip on top adding the two sigma-cut sets for comparison |

In the occurrences figure the two alignment rows are on a different scale from the ones
around them, and their labels say so. An alignment deposits no variants, so its
occurrence-like quantity is the **effective number of amino acid types** at the site,
exp(H): 1 where the column is invariant, 20 where every residue is equally likely. It is a
monotone function of the entropy, not new information, but it is the quantity that answers
"how many different things actually occur here", which is what the rest of that figure
shows.

### One entropy profile per database

`pten_atlas_entropy_<name>.png`, with `<name>` one of:

- **Sampler** — `sampled_T4`, `sampled_T8`, `sampled_T16`, and `sampled_ladder` for all nine
  temperatures stacked.
- **Natural alignments** — `nat_vertebrate`, `nat_orthologs`, `nat_family`, `nat_pdomain`
  (these four are UniRef90), `uniref100_orthologs`, `uniref100_family`, `bfd_family`,
  `mgnify_family`.
- **Tumour** — `cbio_all`, `cbio_recurrent`, `cbio_endometrial`, `cbio_glioblastoma`.
- **ClinVar** — `clinvar_all`, `clinvar_PLP`, `clinvar_VUS`.
- **Population** — `gnomad_all`, `gnomad_ac2`.
- **Merged classes** — `consensus_damaging`, `consensus_tolerated`, `tumour_only`,
  `population_only`.

### Pathogenic against benign

`pten_atlas_contrast_plp_vs_gnomad.png`, `pten_atlas_contrast_tumour_vs_population.png`,
`pten_atlas_contrast_damaging_vs_tolerated.png`. Each has the two densities mirrored about
zero on top and their difference underneath.

### Sequence distance

`pten_atlas_hamming_pairwise.png` and `pten_atlas_hamming_to_reference.png`, one
distribution per database. Hamming distance is counted only over the columns where both
sequences carry a residue, so a short fragment is not penalised for being short.

**Red sampler labels.** Every frame in these two figures is inside its chain's
post-t_eq window already — `energy_rmsd/frames.tsv` starts well past t_eq at every
temperature, T = 1 at move 240 000 against t_eq 180 000, T = 2 at 632 000 against
440 000, T = 16 at 160 000 against 60 000 — so the colour is not about where the window
begins. It marks the stronger question: whether two chains started from different places
have actually met. The test is R-hat on U between a chain started from the reference and
one started from the *Drosophila rhopaloa* homologue, Hamming 175 away, with the usual
1.05 cut.

- **Black, equilibrium demonstrated:** T = 3, 4, 6, 8, 16.
- **Red, not demonstrated:** T = 2, which fails outright at R-hat 1.82 — the homologue
  chain settles about 25 % above the reference chain in U, which looks like a second
  basin rather than a slow arrival — and T = 1, 1.5, 2.5, 5 and 7, which have no second
  start, so the only evidence is each chain's own plateau test. That test passes on a
  frozen chain: at T = 1, 222 of the 324 sites never move in the whole window.
- `sampler, all T` is red because it pools all of them.

The verdicts are read at draw time from
`pten1d5r_study/hot/plots/equilibrium_status.csv`, written by `plot_sweep.py`, so the
figures follow the ladder as chains are added rather than hard-coding a list. If that file
is missing, nothing is marked. `docs/pten_equilibrium.md` section 2.5 is the full
explanation.

### Method figures

`pten_atlas_profile_correlations.png` (the 29 × 29 Spearman matrix between every profile)
and `pten_atlas_entropy_ceiling.png`, explained in section 5 below.

The older per-site figures of the variants report, `figures/pten_var_profile_*.png`, are
superseded by these.

---

## 3. The two shaded backgrounds: yes, they are the domains

Every per-site figure carries two faint background bands, drawn by `domain_bands()`:

- **pale blue, UniProt 14–185** — the **phosphatase domain**, PTEN's catalytic half. It holds
  the P loop (123–130) with the catalytic cysteine C124 and arginine R130, the WPD loop and
  the TI loop. The boundaries are those of Lee et al.\ 1999, the paper that solved 1D5R.
- **pale brown, UniProt 186–351** — the **C2 domain**, which binds the membrane and does no
  chemistry.

They are only a reading aid; nothing in any analysis is computed per domain. The thin strip
before the blue band (7–13) is the N-terminal PIP₂-binding stretch that is in the construct,
and the white gap at 286–309 is the loop that is not.

On `pten_atlas_overview_entropy_ksites.png` there is a **third shading, a stronger blue
vertical stripe at each sampler K-site**, drawn over the domain bands in every panel. The
shaded set is the one defined the way Zambon, Zecchina and Tiana 2024 define K-sites —
zero site entropy at **every** temperature below the structural transition, here T = 1,
1.5, 2, 2.5 and 3 — which selects **44** of the 322 native sites. The two median − 1.5σ
sets at T = 4 and T = 8 are drawn faintly in the strip on top, for comparison only; they
are not shaded. Section 5.6 of `pten_variants.tex` derives the rule and compares the
three.

---

## 4. MGnify and BFD: what those two alignments are

Both are the same thing as the UniRef90 alignment — a set of sequences homologous to the
1D5R chain, from which a per-site entropy is computed — built from a different sequence
database. They exist to test whether the natural reference depends on the database it came
from. Both a3m files come from OpenProteinSet's entry for chain `1d5r_A`, one of the few
hosts the cloud container can reach.

- **BFD**, the Big Fantastic Database, is the large metagenomic plus reference-proteome
  collection assembled for AlphaFold2: roughly 2.5 billion protein sequences clustered at
  30 % identity into about 65 million clusters. The a3m is an HHblits search against
  BFD + Uniclust30. For PTEN it returns 477 sequences, N_eff 468.
- **MGnify** is the EBI's metagenomics resource, protein sequences predicted from
  environmental sequencing — soil, ocean, gut, and so on, mostly microbial. The a3m is a
  jackhmmer search. For PTEN it returns only 27 sequences, because a human tumour suppressor
  has few relatives in environmental samples.

What they are for, and the trap: the site **rankings** agree with UniRef90 (Spearman 0.94 for
BFD, 0.89 for MGnify at the family tier), but the absolute entropies do not. BFD clusters at
30 % identity, so it keeps one representative for a whole group of orthologues and is more
diverse at every site, mean 2.02 nats against UniRef90's 1.66. A fixed cut at 0.5 nats
therefore selects **zero** sites in BFD. **Compare these databases by rank, never by an
absolute threshold.**

---

## 5. `pten_atlas_entropy_ceiling.png`: why you should not trust a variant database's entropy

Four scatter plots, one per variant database. For every site, the horizontal axis is how
many distinct variants have been deposited there and the vertical axis is the per-site
substitution entropy computed from them. The dashed curve is log n.

The point is that the points sit **on** that curve rather than under it. The entropy of a
site is bounded above by log n, where n is the number of variants recorded there, and it
reaches that bound whenever the recorded variants are all different amino acids, which they
nearly always are: a site with one deposited variant has entropy exactly 0, a site with two
different ones has entropy exactly log 2 = 0.69, and so on. So the "entropy" of a variant
database is close to a relabelling of its count, and what it measures is how much attention
that site has had from submitters, not how tolerant the site is.

This is a property of the counting, not of PTEN. An alignment column has hundreds or
thousands of observations, so its entropy is far from log n and is a real measure of
variability; a sampler site has thousands of accepted moves, same thing. A variant database
has between one and about ten.

**The rule it leaves:** quote variant **densities** (variants per SNV-reachable substitution
at the site), never variant entropies. Every number in the report follows that. The
per-database entropy figures for cBioPortal, ClinVar and gnomAD are kept because they are
what was asked for and because the ceiling makes them readable as counts, but they are not
evidence of anything the density does not say better.

---

## 6. Error bars: how the intervals on `pten_var_rank_auc.png` are made

That figure belongs to the variants report, not the atlas, but the recipe is the same
wherever an interval appears in either document.

Each point is an AUC, the Mann-Whitney statistic: the probability that a randomly chosen
damaging variant is scored as more severe than a randomly chosen tolerated one, 0.5 being
chance. The bar around it is a **percentile bootstrap**, `boot_auc()` in
`pten_variants.py`:

1. Hold the two classes separate. Say the contrast has n₁ damaging and n₀ tolerated
   variants.
2. Draw n₁ damaging variants with replacement from the damaging set, and, independently,
   n₀ tolerated ones with replacement from the tolerated set. Resampling **within** each
   class keeps the class sizes fixed, so the resample asks the same question as the data.
3. Recompute the AUC on that resample.
4. Repeat 1000 times (`--bootstrap`, seeded `default_rng(0)`, so the figure is
   reproducible).
5. The bar runs from the 2.5th to the 97.5th percentile of those 1000 values. No normal
   approximation and no standard error: the interval is read straight off the bootstrap
   distribution, which matters because an AUC near 0.9 is bounded above and its sampling
   distribution is not symmetric.

Reference: Efron, "Bootstrap methods: another look at the jackknife", *Annals of
Statistics* 7:1 (1979) 1–26.

**What the bar does and does not cover.** It covers one thing only: that we have this many
variants rather than more. A bar that crosses 0.5, as E2's does on every contrast, means
the data cannot distinguish that energy from chance. The bars are widest where a class is
small, which is why the contrasts resting on 47 consensus-tolerated or 12 autism variants
are the loosest. It does **not** cover the labels being wrong, the databases being
ascertained rather than sampled, or the energy being computed once and deterministically.
Two bars that overlap are not thereby equal, and two drawn from overlapping variant sets
are not independent.

## 7. A reminder: only the SNV-reachable substitutions are ever used

**No figure here uses all 19 substitutions of a site.** The energy scans cover the full
324 x 19 = 6156 single mutants, and the percentiles in the variants report are taken over
those 6156. But every comparison against a database is restricted to the substitutions a
**single nucleotide change can actually reach from the reference codon**. Three numbers
worth remembering, because they are easy to confuse:

| number | what it counts |
|---|---|
| **150 of 380** | ordered amino acid pairs reachable by one base change anywhere in the genetic code, irrespective of the codon actually used |
| **1906 of 6118** | substitutions reachable at the real codons of the construct, over its 322 native sites (6118 = 322 x 19) |
| **2 to 9** | reachable substitutions at a single site, depending on its codon |
| 6156 | 324 x 19, the energy scan's denominator, which includes the two non-native sites and every unreachable substitution |

The restriction is not a convenience. A substitution no point mutation can produce can never
appear in a tumour catalogue or a population database however tolerated or however lethal it
is, so counting it in a denominator manufactures a depletion that belongs to the genetic
code and not to PTEN. Every density in these figures is therefore **variants per reachable
substitution at that site**, never per 19, and every enrichment is measured against a
uniform draw over the 1906, not over the 6118. The same restriction is applied to the
AUC contrasts, which is the `snv` half of `rank_auc.tsv`.

Reachability is computed from the reference codon only, forward one base at a time; the
construct's own codons come from the three databases' DNA fields, and the 31 calls that rest
instead on the VAMP-seq `snv` column are the sites where those fields leave the codon
ambiguous. Section 2.3 of `pten_variants.tex` has the seven-step derivation.

**A second restriction, worth keeping beside it: VUS enter no class.** Of the 1081
SNV-reachable variants inside the construct, 624 are ClinVar "uncertain significance" and
114 more are "conflicting interpretations". Neither group is in consensus damaging (P/LP or
recurrent in two or more tumours) nor in consensus tolerated (gnomAD AC >= 2 and not P/LP),
so the AUCs and enrichments rest on the labelled minority. The `clinvar_VUS` figures show
where the unlabelled bulk sits; they are not a class to be predicted. Their profile is
informative in one direction only: VUS density correlates *positively* with the sampler's
entropy (+0.12 to +0.16), the opposite sign from P/LP, as one would expect if VUS collect
where nothing is at stake and nobody has had reason to settle the call.

Finally, a site with no bar at all in a figure means nothing was deposited there, which
mixes "nothing is tolerated here" with "nobody has looked". That is why the report leans on
densities and rank correlations rather than on presence or absence at a given site.

## 8. What changed

### 2026-12-03

- The two Hamming figures label a sampler temperature in red when its equilibrium is not
  demonstrated by R-hat across two starts, read live from
  `pten1d5r_study/hot/plots/equilibrium_status.csv`.

### 2026-12-01

- `overview_occurrences` gained ClinVar all missense and the two ortholog alignments as
  effective amino acid counts.
- `overview_entropy` gained ClinVar all missense, UniRef100 orthologues and UniRef100
  family, and its UniRef90 rows are now labelled as such.
- New figure `pten_atlas_overview_entropy_ksites.png`, shading the 44 Zambon-rule K-sites.
- New per-database figure `pten_atlas_entropy_uniref100_orthologs.png`.
- This document.
