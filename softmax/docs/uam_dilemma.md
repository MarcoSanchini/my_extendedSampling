# Is U_am the right energy? Verdicts on the supervisor's three claims

2026-12-10. Everything below was measured on data already in the repo, in the cloud, with no new
GPU time. Scripts: `softmax/monte_carlo/uam_additivity.py`, `uam_vs_randomforest.py`,
`plot_uam_landscape.py` (commit eb95368 on main). Figure: `uam_landscape.png`.

Reminder of what the energy is:

    U_am(s) = sum over pairs i<j of [ log A_ij(s) - log A_ij(reference) ]^2

over ESM3's symmetrised final-layer attention map. No experimental structure enters it, and
**U_am(reference) = 0 is the global minimum by construction**. That single fact drives most of
what follows.

---

## Summary of the verdicts

| Claim | Verdict |
|---|---|
| "The energy preserves the fold" | **Confirmed**, and strongly. |
| "Folding homologues have a much higher energy than the reference, so it is the wrong energy to sample sequence space" | **Confirmed, and worse than stated.** Homologues are not merely above the reference; they are above *every single one* of the sampler's own frames at the same distance. But the diagnosis needs a correction: the sampler picks the *same sites* as evolution. The energy is right about where, wrong about how much. |
| "It predicts tumour variants and K-sites, but we don't know why" | **Now largely explained**, and it splits in two: the site-level signal is burial plus conservation and is reproducible without any energy; the substitution-level signal is genuine and is not. |
| "A random forest would do the job better" | **True for ranking variants pooled, false within a site, and the wrong instrument for the thesis.** Details below. |

And one result nobody asked for, which may matter more than any of the above:

> **Inside the folded regime, U_am is almost exactly an independent-site model.** Over the
> sampler's own frames, the sum of the 324x19 single-mutant costs predicts the measured U_am with
> Spearman **+0.993** pooled and **+0.92 at T <= 2**, with a near-constant factor of 0.40
> (sd 0.02). If that holds at the level of individual moves, the GPU can leave the Monte Carlo
> loop entirely.

---

## 1. "The energy preserves the fold" — confirmed

Already established (`energy_rmsd.pdf`) and re-confirmed this morning:

- Every sampled sequence decodes onto the PTEN fold, 2.01 A at T=1 to 2.30 A at T=16, against
  1.98 A for the reference's own decode, over 10 to 268 mutations.
- Random mutants lose the fold at a midpoint of 55 substitutions [48, 64]; none of twenty survives
  from 105 up.
- At matched Hamming distance, U_am separates random from sampled with AUC 1.000 in every band.
- Today: with equal numbers of random and sampled sequences per bin, rho(U_am, RMSD) is +0.75 to
  +0.9 at every distance.

So as a **folded/not-folded discriminator** U_am is excellent. The dilemma is about what it does
*inside* the folded set.

## 2. "Homologues have much too high an energy" — confirmed, and sharper than stated

Measured on the 8 natural PTEN homologues that were scored for the alt-start work. All of them
fold (RMSD 2.0-3.2 A, TM 0.88-0.94, pLDDT 79-89).

| Organism | Hd | U_am | Sampler's median U at the same Hd | Random mutants' median |
|---|---|---|---|---|
| Oreochromis | 47 | 5803 | 154 | 4198 |
| Solea senegalensis | 55 | 6229 | 164 | 5387 |
| Electrophorus electricus | 63 | 8116 | 260 | 6802 |
| Periophthalmus | 94 | 1475 | 443 | 18809 |
| Mytilus | 117 | 2077 | 610 | 31582 |
| Macrostomum lignano | 168 | 4577 | 1004 | 72151 |
| Maniola jurtina | 169 | 4713 | 1006 | 72151 |
| Drosophila rhopaloa | 175 | 5736 | 1036 | 72441 |

Two readings, and both matter.

**(a) Against the sampler's own ensemble, the homologues are off the scale.** Every one of them is
above 99.7-100% of the sampled frames at its own distance, by a factor of 3 to 40. A real,
folding, functional PTEN is an energetic outlier of the ensemble that the energy generates. Put
the other way: the Drosophila PTEN at Hd 175 has the energy of the T=64 ensemble, which sits at
Hd 271. **The energy charges a natural homologue what it charges a sequence 100 substitutions
further out.**

**(b) Against random mutants, the homologues are rescued only far away.** At Hd 94-175 they sit far
below the random cloud, which is a success. At Hd 47-63 the three fish homologues sit *above* 62
to 66 percent of random mutants at the same distance. At short range the energy prefers random
damage to real evolution.

Those three are also the ones whose substitutions come in **contiguous blocks** (longest runs of
15, 11 and 20 consecutive positions, against 3.8 for a sampled frame at the same distance), and
they are the three with the lowest pLDDT. That gives a concrete, testable sub-hypothesis (H3
below): U_am punishes *clustered* divergence super-additively, and natural homologues diverge in
blocks, in variable loops and the tail, while the sampler scatters its mutations.

**The correction to the claim.** The energy is not wrong about *which sites* can change. The
mutated positions of the sampler and of the natural homologues have statistically the same
character, and both differ sharply from chance:

| | mean RSA of mutated sites | mean family entropy of mutated sites |
|---|---|---|
| sampler, Hd 75-125 | 34.4 | 1.92 |
| natural homologues, Hd 75-125 | 34.8 | 2.13 |
| random mutants | 25.7 | 1.66 |
| all 324 sites | 25.6 | 1.66 |

So U_am-driven sampling reproduces evolution's *choice of positions* well. What it gets wrong is
the *price*: it has no way to make a real homologue cheap.

### Why, mechanically (and why no parameter can fix it)

**H1 — reference-anchored unimodality.** U_am is a squared distance in map space from one
particular sequence. Its Boltzmann measure is therefore a single basin centred on the human
protein, at every temperature. A protein family is multi-modal: the fish PTEN and the Drosophila
PTEN are their own minima of the real evolutionary landscape, and no distance-from-one-member
energy can place them at the bottom. **This is a property of the functional form, not of a
parameter.** Raising T widens the basin, it does not create new ones. The measured consequence is
exactly what the supervisor noticed.

**H2 — a quadratic distance cannot credit compensation.** Natural divergence is full of
coevolving pairs: a buried change tolerated because a partner changed too. Function is restored,
but the *reference's* attention map is not, so U_am charges for both substitutions. Every
mechanism that makes real homologues viable is invisible to it.

**H3 — clustering is punished super-additively.** Evidence above; test B settles it.

An important corollary for how we talk about this: "the homologue has higher energy than the
reference" is not by itself an indictment — in any reference-anchored energy it must. The
indictment is the comparison with the *sampler's own frames at the same distance*, which is the
number in the table above and the one to show the supervisor.

## 3. Why it predicts tumour variants and K-sites

Two separate mechanisms, and they can now be told apart.

**Site level is burial plus conservation.** A random forest trained on cheap features only — RSA,
family and ortholog MSA entropy, domain, position, which residue replaces which, and
hydropathy/volume/charge/polarity deltas, **with no energy at all** — reaches Spearman +0.503
against VAMP-seq abundance and +0.591 against Mighell activity (5-fold cross-validation grouped by
site, so no site is in both train and test). Adding U_am moves that to +0.519 and +0.611. In other
words, almost everything U_am knows about *which site* is already in burial and the alignment.
That is not a criticism: it is the correct null, and U_am gets there with no training data.

**Substitution level is real and is not reproducible from cheap features.** Asking "at this site,
which substitution is worse", U_am scores +0.316 (abundance) and +0.339 (activity), while the
supervised forest scores only +0.260 and +0.283 *with thousands of labels*. This is where U_am is
genuinely adding something, and it is consistent with the ProteinGym picture: U_am's +0.345/+0.365
sit just under the zero-shot state of the art, 0.39-0.46.

**So the answer to "we don't know why" is:** U_am behaves as an ordinary zero-shot variant-effect
predictor of the sequence-model family, because an attention map is a structure-sensitive readout
of the *sequence* model. The K-site enrichment follows with no extra magic: at low T the Boltzmann
measure freezes exactly the sites whose nineteen single mutants are all expensive, those are the
sites where the fold is sensitive, and that is where damaging variants concentrate. The asymmetry
that rules out "it just marks buried residues" is already measured: sampled entropy against
damaging density is -0.47 while against gnomAD density it is +0.10.

## 4. Should we train a random forest instead?

**For predicting variants: it would win on the pooled ranking and lose within a site, and it
cannot do what the thesis needs.**

- It wins pooled (+0.50/+0.59 against +0.345/+0.365) using no energy at all.
- It loses within a site (+0.26/+0.28 against +0.32/+0.34), which is the comparison that is not
  trivially burial.
- It is partly circular. Training on ClinVar/VAMP-seq to predict ClinVar/VAMP-seq makes a
  predictor, not a result; there are already fifteen such predictor columns in our own
  `PTEN_variant_data.tsv`, and AlphaMissense/REVEL/CADD are better-trained versions of the same
  idea. Beating them is not the thesis.
- Decisively: **a random forest has no energy, so it has no ensemble, no temperature, no entropy
  and no K-sites.** Zambon's K-site definition is a statement about a Boltzmann measure below a
  structural transition. A forest cannot produce one.

**What a forest is genuinely good for here, and what I would keep:** exactly the decomposition
above, as a *control* in the thesis. "A supervised model on burial and conservation reaches +0.50;
our unsupervised energy reaches +0.345 overall and beats that model within a site" is a far
stronger and more honest sentence than either number alone. The script is written and the numbers
are in `randomforest.csv`.

## 5. The unrequested result: U_am is nearly an independent-site model

Using the 324x19 single-mutant scan to predict each sequence's energy as
`U_add = sum over mutated sites of dU(site, residue)`:

| group | Hd band | measured U_am | additive prediction | ratio |
|---|---|---|---|---|
| sampled | 19 | 52 | 130 | 0.41 |
| sampled | 124 | 629 | 1647 | 0.38 |
| sampled | 216 | 1799 | 5041 | 0.36 |
| random | 60 | 6118 | 3347 | 1.72 |
| random | 123 | 35408 | 7182 | 5.17 |
| random | 170 | 70945 | 9913 | 6.87 |

- **On the sampler's own frames the ratio is 0.35-0.41 with a standard deviation of 0.02**, and the
  rank agreement is +0.993 pooled, +0.92 at T = 1-2, +0.75-0.79 at T = 3-4, +0.44-0.53 at T = 5-8.
- **On random mutants it explodes to 7x.** The same additive model that is nearly exact for the
  sampler is wrong by an order of magnitude for random damage. That is the cooperative collapse of
  the fold, and it is the reason U_am separates folded from unfolded so cleanly.
- Natural homologues are intermediate (0.56-0.83 at Hd 94-175), and super-additive (1.5-3.3) for
  the three block-divergent fish sequences.

Two consequences:

1. **A caution.** In the regime where the K-sites are defined, the sampler is exploring a landscape
   that is almost the sum of its single-mutant costs. The question "does the chain tell us anything
   the 324x19 scan does not?" is now a quantitative one, and it is cheap to answer.
2. **A speed-up, and it is the thesis's stated aim.** If the near-additivity also holds for the
   move-level dU, the Monte Carlo loop needs no GPU at all: precompute the table once (4.5 min),
   then run millions of moves per second on the CPU. The whole eleven-temperature ladder, which has
   cost weeks, becomes minutes, and the comparison between the surrogate and the real chain
   measures the epistasis exactly.

The caveat is real: the ensemble-level agreement is over totals, while Metropolis uses
dU(i, a | current state), and the table holds dU(i, a | reference). That is what experiment C
measures.

---

## 6. If U_am is not the right energy to sample with, what is?

Four options, in the order I would try them.

**(a) Keep U_am, and state what it is.** It is a structure-restraint energy, in the spirit of
fixed-backbone design: "sequences whose ESM3 attention map stays near this protein's". The
ensemble it generates is an answer to a well-posed question that is *not* "what does this family
look like". Much of the thesis stands as it is; the homologue result becomes a characterisation
rather than a flaw. Cost: nothing. This is the minimum move and it should be in the write-up
whatever else we do.

**(b) Add a family-likelihood term: U = U_am + lambda * U_pll.** The pseudo-likelihood
`U_pll(s) = -sum_i log p(s_i | s_without_i)` from ESM3's own sequence head is a proper
evolutionary energy with no reference anchor, and natural homologues are low in it by
construction. A single-site conditional costs one forward pass, the same as a move does now, so
the sampler's speed is unchanged. This keeps Zambon's framework (an energy, a temperature, a
transition, K-sites) while curing the unimodality. **This is the one I would recommend**, and
the diagnostic in (d) tells us lambda.

**(c) Fit a Potts/DCA model on the PTEN family alignment** (2716 sequences, already in the repo).
This is the classical statistical-physics energy of exactly this literature, it is multi-modal by
construction, it has no GPU in the loop at all, and it makes natural homologues low-energy by
definition. It would also be the honest baseline for whatever we keep: if a Potts model reproduces
the K-sites as well as the ESM3 sampler, that is an important negative result; if it does not,
the ESM3 energy has earned its cost. CPU only.

**(d) A standing acceptance test for any candidate energy.** Any energy we propose should be
checked by: *are natural homologues typical of the ensemble it generates at some temperature,
rather than outliers of it?* Concretely, their percentile within the ensemble at matched Hamming
distance. U_am scores 99.7-100%, which is a failure. The test costs one scoring run and should go
in the thesis as a criterion.

---

## 7. Experiments proposed, with cost

Three GPU jobs; the frame files for A and B are already written and pushed, and the code change
for C is in. All run from `softmax/monte_carlo` after `git pull`.

### A. The natural-homologue curve — 127 homologues, Hd 2 to 175 (~1 min)

Turns the 8 points above into a curve, with 12 homologues per 10-wide Hamming band mined from
the family alignment. This is the figure that answers the supervisor directly.

```
nohup python -u energy_vs_rmsd.py score --ref pten_1d5r --frames energy_rmsd/natural_frames.tsv \
    --out energy_rmsd/natural_scores.csv --recheck-am 200 > natural_score.log 2>&1 &
```
`--recheck-am 200` is required: these sequences have no logged U, so U_am has to be computed
rather than copied.

### B. Block against scattered divergence — 300 sequences (~1 min)

Tests H3. 25 scattered and 25 block-clustered random mutants at each of N = 25, 50, 75, 100, 150,
200, same mutation counts, same draw.

```
nohup python -u energy_vs_rmsd.py score --ref pten_1d5r --frames energy_rmsd/block_frames.tsv \
    --out energy_rmsd/block_scores.csv --recheck-am 300 > block_score.log 2>&1 &
```

### C. Does the additive surrogate survive at move level? (~10 min)

`scan_single_mutants.py` now takes `--from-seq`: it scans the nineteen substitutions of every site
from an equilibrated background instead of the reference, while still measuring U_am against the
reference, so the output is the dU a Monte Carlo move would actually see. Compare with the
reference's own table.

```
nohup python -u scan_single_mutants.py --ref pten_1d5r --batch 1 \
    --from-seq pten1d5r_study/alt_start/start_near63.txt \
    --out pten_natural/pten_single_mutants_fromT2.csv > scan_fromT2.log 2>&1 &
```
If the rank agreement with the reference table is high, the GPU-free sampler of section 5 is on,
and it is worth a week of the thesis. If it is low, we have measured the epistasis and the
expensive sampler is justified — which is also a result.

Order I would run them in: A (answers the supervisor), C (decides a big methodological question),
B (explains a detail). Together they are about 12 minutes of card time.

---

## 8. What I would put in front of the supervisor

1. The energy is an excellent foldability discriminator and a decent zero-shot variant predictor,
   but it is a **restraint toward one sequence**, not a model of a family. Its ensemble is
   unimodal by construction, so folding homologues *must* be outliers of it. The measurement is
   the table in section 2, and it is more damning than expected: 99.7-100th percentile.
2. The sampler nonetheless picks the **same positions** as natural evolution. That part works and
   should be claimed.
3. The variant and K-site performance is **not a mystery**: site level is burial plus
   conservation, substitution level is a genuine sequence-model signal that a supervised forest
   does not match.
4. A random forest is the right *control*, not the right *instrument*: it has no ensemble, so it
   cannot produce K-sites at all.
5. The concrete proposal is **U_am plus a pseudo-likelihood term**, with a Potts model on the
   family as the baseline, and a standing test that natural homologues must be typical of the
   ensemble rather than outliers.
6. Independently of all this, the energy looks **nearly additive** in the folded regime, which
   may remove the GPU from the sampling loop — directly on the thesis's stated aim of speeding
   the method up.
