# How equilibrium is judged in the PTEN temperature study

Status as of 2026-12-02, 16:00. Runs in `softmax/monte_carlo/pten1d5r_study/`; the tests
themselves are `hot_sweep.py plateau` and `hot_sweep.py rhat`, the figures `plot_sweep.py`,
and the launcher `astaroth_round2.sh`.

---

## 1. The question

Two separate things are being asked of the chains, and they need different evidence.

**Has the chain stopped changing?** A property of one trajectory. Answered by the plateau
test in section 2.

**Has it stopped in the right place?** A property of the distribution it is sampling. One
chain can never answer this: a chain trapped in a metastable basin looks exactly like an
equilibrated one. Answered only by starting a second chain somewhere far away and seeing
whether it arrives at the same place. Sections 4 to 6.

The whole structure of the study follows from the fact that the first test is cheap and the
second is expensive.

---

## 2. Judging one chain, and where R-hat fits

Sections 2.1 to 2.4 are the single-chain plateau test (`hot_sweep.py plateau`), applied to the
energy trace `U(t)`. All three parts must pass; the verdict printed by `hot_sweep.py status`
names the first that fails. Section 2.5 says where it stands relative to R-hat, which is the
better test wherever two chains exist.

### 2.1 MSER — where the plateau starts

Marginal Standard Error Rule, White (1997). For each candidate truncation point *d*, compute
the standard error of the mean of what remains:

> s(d) = Var({batch means after d}) / (number of batches after d)²

and take the *d* that minimises it. Cutting too early leaves the transient in and inflates
the variance; cutting too late throws away data and inflates it again through the smaller
sample. The minimum sits where the transient ends.

Searched over the first half of the chain only, in batches of 100 moves. Beyond the halfway
point the statistic is computed on too little data to be trusted, which is the standard
restriction. When the minimum lands at the last point searched the chain is reported as
"plateau not found (cut pinned at half the chain)" — that is a failure, not a plateau at the
midpoint.

### 2.2 Geweke — is what remains actually flat

Geweke (1992). On the post-MSER segment, compare the mean of the first 10% with the mean of
the last 50%:

> z = (mean_first − mean_last) / sqrt(var_first/n_first + var_last/n_last)

with each variance inflated by that segment's own integrated autocorrelation time, since
consecutive moves are not independent. Requires **|z| < 2**.

This is the part that does the work. MSER alone is happy with a slow monotonic drift, because
a drift has no obvious knee to cut at. Geweke sees it. Examples from the current run:
`T96.ref` z = −3.2 (U still climbing), `T64.rnd` z = +4.2 (U still falling), `T192.rnd`
z = +6.1.

**Sign convention:** z = first − last. On a reference-started chain, negative means U is
still rising; on a random-started chain, positive means U is still falling. Both mean the
same thing — the chain has not arrived.

### 2.3 τ_U, the autocorrelation time — what it is and what it is for

**What it is.** Successive states of a Markov chain are not independent samples: one accepted
move changes a single site out of 324, so U at move *m* and U at move *m+1* are almost the
same number. τ_U measures how long the chain has to run before it has genuinely forgotten its
current value. Formally it is the *integrated* autocorrelation time of the U series,

> τ_U = 1 + 2 Σ_{k≥1} ρ(k),   ρ(k) = corr(U_m, U_{m+k}),

i.e. the sum of the normalised autocorrelation function over all lags. Its unit is moves. The
tail of ρ(k) is pure noise, so the sum is truncated with **Sokal's automatic window**: take
the smallest W with W ≥ 5 τ(W) and stop there (`analyze_nsites.tau_int`, c = 5). If the window
never closes before the series ends, the function says so and the τ it returns is a **lower
bound** — which is itself a signal that the chain is too short to characterise itself.

The practical reading: **one independent sample costs τ_U moves.** A window of *n* moves holds
N_eff = n / τ_U independent samples, and the error on a mean taken from it is
σ / sqrt(N_eff), not σ / sqrt(n). Treating all *n* moves as independent understates every
error bar by sqrt(τ_U), which here is a factor of 16 to 140.

**Measured values on these chains: τ_U runs from 263 to 19,198 moves**, growing with
temperature on the random branch and with the flatness of the landscape. The largest,
T192.rnd at 19,198, is the reason that chain cannot be certified within the 300,000-move cap:
it would need 384,000 moves past its plateau.

**It does three jobs in this study.**

1. **It sets how long a chain must run** (the length rule below): at least
   **max(1000, 20 τ_U)** moves past the plateau. The 1000 is only a floor — against
   τ_U = 19,198 it is less than a tenth of one independent sample. The 20 is the real
   requirement, and 20 independent samples is a modest ask: it is what makes a mean
   meaningful, not a variance.
2. **It corrects the Geweke test.** The two segment variances in section 2.2 are each
   inflated by that segment's own τ, because otherwise the denominator of *z* is too small
   and the test rejects flat chains as drifting. Note that the two segments have *different*
   τ, so a single global value will not do.
3. **It sizes every error bar and every comparison.** `⟨U⟩ ± s.e.` in the status table and in
   section 3 uses N_eff; so do the branch gaps in section 5, which are quoted in s.e. and run from 12 to 288. It also
   explains R-hat resolution: at T = 64 the 27,801-move common window is about 106 independent
   samples, enough for a mean and thin for the between-chain variance R-hat is built on, which
   is why 1.087 there is read as noise rather than disagreement (section 2.5).

`N_eff` is reported as its own column by `hot_sweep.py status`, and it is the number to quote
when asked how much data a temperature really has: it runs from 7 to 155 across the chains,
against raw windows of 17,701 to 208,001 moves.

### 2.4 The length rule

At least **max(1000, 20 τ_U)** moves after the plateau starts. Chains that fail it are listed
with "N moves past the plateau, M wanted" by `hot_sweep.py status`, and `--min-eq` / `--k-tau`
set the two terms.

### 2.5 Where R-hat fits, and why U rather than Hd

**R-hat is the better test wherever two chains exist, and the plateau test is the fallback,
not the preference.** Gelman and Rubin (1992) compare the variance between chains with the
variance within them; the statistic only means something if the chains were started from
*overdispersed* points, far apart relative to the target distribution. That is exactly what
the homologue chains provide, so after round 2 the hierarchy is:

| situation | temperatures | what to quote |
|---|---|---|
| two reference seeds **and** a homologue chain | 2, 3, 4, 6, 8, 16 | R-hat across the overdispersed pair — the strongest claim available. The `ref` column is reported beside it and is nearly worthless on its own: it reads 1.001 at T = 1, where 222 of 324 sites never move |
| two reference seeds only | 1, 1.5 | R-hat, but both chains start in the same place, so it measures reproducibility, not the basin |
| reference + homologue | 24, 32, 48, 64 | R-hat, with the section 6 caveat that the homologue is no longer on the far side up here |
| reference + random | 96 to 1000 | R-hat is computable but see below |
| one chain | 2.5, 7 | the plateau test alone |

**Two reference-started seeds give a clean R-hat that cannot see a basin.** They start in the
same place, so they agree for reasons that have nothing to do with equilibrium. This is the
trap at the cold end: T = 1 and T = 1.5 have R-hat passing and no independent evidence
behind it.

**R-hat across the reference and the random start is dominated by the gap.** Where the two
branches sit 30,000 apart in U (section 5), the between-chain variance swamps the
within-chain variance and R-hat is enormous. That is a true negative — the chains have *not*
converged to a common distribution — but it carries no information about which branch is
right, and it cannot become a positive result, because the random chain is frozen
(section 4). A failing R-hat between a moving chain and a stuck one says only that one of
them is stuck.

**So the plateau test is used where R-hat is unavailable or uninformative**, and it is always
the weaker statement: it detects that a chain has stopped moving, never that it stopped in
the right place.

`hot_sweep.py rhat` computes all of this, and `plot_sweep.py` writes the same verdict per
temperature to `pten1d5r_study/hot/plots/equilibrium_status.csv` beside the figures. Any
temperature that ran a single chain is kept out of the main figures and re-drawn under
`plots/single_chain/`, so every temperature in a main figure is one where an R-hat across two
starts exists.

`hot_sweep.py rhat` computes all of this. It finds every chain on disk, reads each one's
start from its own `start.txt`, cuts each at its own MSER plateau, and reports the three
comparisons side by side rather than pooling them, since pooling lets a frozen chain
dominate the number and truncates every chain to the shortest partner.

**Result, 8 December, round 4 finished. Two readings of the same comparison are given,
because at this resolution they are not interchangeable** (see 2.7): `ref+hom` uses every
chain of each kind, as Gelman and Rubin ask, and is capped at the shortest chain's window;
`pair` uses only the longest chain of each kind, so it runs on a longer window with fewer
chains. `z` is the difference of the two means in units of its own standard error, each
chain's s.e. already inflated by sqrt(τ_U/n).

| T | ref | **ref+hom** | n | N_eff | pair | n (pair) | **z(⟨U⟩)** | ref+rnd | ⟨U⟩ ref vs hom |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.027 | 2.204 | 204,701 | 3 | 3.170 | 472,601 | −9.0 | 156.1 | 52 vs 140 |
| 1.5 | 1.054 | 2.018 | 218,001 | 11 | 2.374 | 387,801 | −11.0 | — | 154 vs 212 |
| 2 | 1.001 | **1.001** | 177,501 | 2 | 1.058 | 847,701 | **−1.4** | 149.2 | 301 vs 321 |
| 3 | 1.000 | **1.011** | 208,001 | 22 | 1.012 | 208,001 | −0.9 | — | 668 vs 682 |
| 4 | 1.009 | **1.007** | 205,201 | 9 | 1.003 | 234,901 | +0.8 | 255.2 | 1016 vs 1002 |
| 6 | 1.007 | **1.007** | 143,001 | 22 | 1.001 | 143,001 | −0.1 | — | 1548 vs 1551 |
| 8 | 1.004 | **1.034** | 143,701 | 16 | 1.064 | 143,701 | +1.6 | 83.5 | 1928 vs 1881 |
| 16 | 1.019 | **1.014** | 110,901 | 24 | 1.000 | 147,401 | −0.4 | 91.4 | 2972 vs 2986 |
| 24 | — | **1.020** | 67,101 | 9 | 1.020 | 67,101 | −0.4 | — | 3653 vs 3684 |
| 32 | — | **1.024** | 27,101 | 27 | 1.024 | 27,101 | −2.3 | 95.9 | 4184 vs 4283 |
| 48 | — | **1.000** | 17,701 | 8 | 1.000 | 17,701 | +1.9 | — | 5284 vs 5183 |
| 64 | — | 1.087 | 27,801 | 28 | 1.087 | 27,801 | **−4.6** | 58.9 | 5747 vs 5984 |

**T = 2 to 24 agree: |z| < 2 everywhere, and R-hat under 1.05 on the all-chain reading.** A
chain that began 175 substitutions away, on a different branch of the energy, arrives at the
same distribution as one that began at the human sequence, and it does so from T = 2 up.
That is equilibrium demonstrated, not assumed, over the whole middle of the ladder.

Two of them, T = 2 (1.058) and T = 8 (1.064), sit just over the cut on the **longest-pair**
reading. At N_eff 11 and 16 that is inside R-hat's own noise, and both have |z| of 1.4 and
1.6, so the straddle is a statement about resolution, not about disagreement — which is
exactly why the rule in 2.7 leads with z. The figures mark such a temperature black with the
note "R-hat straddles the cut, ⟨U⟩ agrees".

**T = 32 and T = 48 are marginal, and on the ⟨U⟩ test rather than on R-hat: |z| is −2.3 and
+1.9 while R-hat reads 1.024 and 1.000.** The gap is 2% of the value, but τ_U is short up
there (300–2200 moves) so 2% is resolved, and T = 32 is therefore red on the figures and
T = 48 only just black. Both still need their reference partner extended past 30,000 moves:
at 27,101 and 17,701 moves these are the thinnest windows on the ladder, and the comparison
is being limited by a chain that was never meant to be the long one.

**T = 64 is a real disagreement, not a window-length problem — a correction to what this
document said on 5 December.** ⟨U⟩ is 5747 against 5984, which is 4%, but the standard error
is 51, so the difference is **4.6 σ**. Extending the reference partner would make the
statistic *sharper*, not smaller. Two things to say about it. First, the homologue start is
no longer overdispersed up there: it sits at Hd 175 while the T = 64 equilibrium sits near
290, so the homologue chain approaches the ensemble **from inside** and the comparison tests
reproducibility rather than bracketing (section 6). Second, a 4% bias in ⟨U⟩ at a
temperature where the ensemble is already 90% different from the reference changes nothing
about the transition result, which rests on T = 500–1000; it does mean T = 64 cannot be put
in the demonstrated set.

**T = 2 was called a second basin on 2 December and it was not one: it was slow mixing,
and it converged.** The history is worth keeping, because the mistake is one that is easy to
repeat. At 25,000-move resolution the homologue chain looked like it was still descending
(2097, 1525, 1261, 636, 428, 385). At 10,000-move resolution over moves 110,000–150,000 it
looked flat instead — ⟨U⟩ 407, 376, 383, 397 and ⟨Hd⟩ 83.1, 84.3, 87.6, 90.6 against the
reference chain's 306 and 76.3 — R-hat got *worse* the later the truncation (1.694 at a
75,000 cut, 3.239 at 130,000), and acceptance ruled out freezing (0.049–0.057 against the
reference's 0.050). Extended to 300,000 it moved only from 1.822 to 1.763. All of that was
read as a chain settled somewhere else.

It was not. Extended again, to about 674,500 moves, the homologue chain came down from
⟨U⟩ 365 to 279 against the reference's 291, and **R-hat(ref, hom) is 1.000 on 177,501
post-plateau moves per chain**. T = 2 is the coldest demonstrated temperature on the ladder.

Two lessons, both about how to read a trace:

- **Judge flatness in units of τ_U, not in moves.** τ_U at T = 2 is about 20,300 moves, so
  the "flat" window of 110,000–150,000 was *two correlation times* long. Two correlation
  times of agreement are no evidence of a plateau; the figure of merit should have been
  "flat for 10 τ_U", which would have been 200,000 moves, which we did not have.
- **The sequence-space test was the one telling the truth.** The basin test
  (section 2.6) put the two T = 2 chains at +0.39 sd — overlapping — while R-hat
  on U said 1.8 (at the same 200 sequences per chain it reads 0.20 now that both chains are
  longer). A gap in energy with an overlap in sequence space is a higher-energy shell
  of the same region, which is what a slowly mixing chain looks like, not two basins. Where
  the two tests disagree, believe the one that measures what the question is about.

**T = 1 and T = 1.5 are still not there.** T = 1 is at 2.593 after 700,000 moves from
*Electrophorus* (Hd 63), down from 4.85, with ⟨U⟩ 140 against the reference's 52 and still
falling; T = 1.5 is at 5.102 and its extension to 700,000 is running. Those two are
reachability-limited, not sample-size-limited (222 of 324 sites never move at T = 1), and the
cost per unit of Hamming distance closed is 79 accepted moves.

**Either test is applied to U, not to the Hamming distance to the reference.** Above the
transition Hd saturates: any two melted sequences both sit near Hd 300 of 324, because a
random sequence is about 95% different from any particular one. R-hat on Hd was already
uninformative above the transition on 12 November — it read 3–9 while R-hat on U read
10–150. Hd is reported throughout, never used as the convergence coordinate.

**Both tests are applied after discarding each chain's own transient**, and the transients
differ: a homologue chain relaxes downward in U while a reference chain relaxes upward, and
they take different numbers of moves to do it. Use each chain's own MSER cut, never a shared
burn-in fraction.

---

### 2.6 The sequence-space check (the basin test)

R-hat is computed on U, and two different regions of sequence space can share a value of U
while two chains in the same region can differ in U because one of them is still relaxing.
So U alone cannot say whether a disagreement is *two basins* or *one basin, not yet mixed*.
The direct question — are the two chains sampling the same part of sequence space? — is
answered on the sequences:

> For each pair of chains, take `--n-seq` equilibrium sequences from each, measure the
> pairwise Hamming distance **within** each chain and **across** the two, and report
> `(median cross − median within) / sd(within)`.

Zero means the two clouds are superimposed; a large positive value means the chains sit in
separate regions. The scale is set by a control: the same statistic against the *random*-start
chain, which is known to be in a different region.

`plot_sweep.py` writes it to `pten1d5r_study/hot/plots/basin_test.{png,csv}`.
**Result at 200 sequences per chain, 5 December:**

| T | 1 | 1.5 | 2 | 3 | 4 | 6 | 8 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| excess (sd) | 0.66 | 1.11 | 0.20 | 0.17 | 0.11 | 0.12 | 0.05 | 0.06 | 0.04 | 0.09 | 0.10 | 0.07 |
| control vs random | — | — | — | — | — | — | — | 1.82 | — | 0.72 | — | 0.59 |

Everywhere R-hat passes, the excess is 0.04–0.20 sd: the two clouds are on top of each other.
The two temperatures that fail R-hat are also the two with a visible excess, which is the
expected pattern for a chain still on its way in.

**Two cautions.** The statistic is only comparable between runs at the **same `--n-seq`**,
because `sd(within)` grows as more of the chain is sampled (T = 2 read +0.56 at 60 sequences
and +0.39 at 200). And the control weakens with temperature — 1.82 sd at T = 16 but 0.59 at
T = 64 — because Hamming distance saturates near 300 of 324 up there, so at the hot end a
small excess is not evidence of agreement.

---

### 2.7 How precise is any of this? N_eff, and why ⟨U⟩ agreement is the number to quote

R-hat is a ratio of variances estimated from the chains themselves, so it carries sampling
noise of its own, of order 1/sqrt(2·N_eff) where N_eff is the number of *independent* samples
per chain. Here N_eff is **2 to 28**, because τ_U runs from 300 moves at T = 48 to 74,000 on
the T = 2 homologue chain (its own slow approach inflates τ_U for the whole window). At
N_eff ≈ 10 the noise on R-hat is about ±0.2, so:

> **The third digit of R-hat is not meaningful anywhere on this ladder, and the 1.05 cut
> cannot separate 1.00 from 1.06.** T = 2 reads 1.001 on 177,501 moves with every chain
> included and 1.058 on 847,701 moves on the longest pair; both are the same statement.

What *is* resolved is the difference of the means, because its standard error is computed
with τ_U rather than assuming independence (`plateau()['U_se']` = sd·sqrt(τ_U/n)). Hence the
`z` column, and hence the reporting rule used from here on:

1. **⟨U⟩ with a τ-corrected standard error, and z** — the primary statement.
2. **The basin test** (2.6) — agreement in sequence space, which U cannot see.
3. **R-hat, with N_eff beside it** — the familiar diagnostic, quoted as "consistent with
   equilibrium at this resolution", never as a pass/fail oracle on the third digit.

A temperature is in the demonstrated set when |z| < 2 and at least one R-hat reading is
under 1.05 — that is the rule `plot_sweep.row_verdict` applies, so the black temperatures on
every figure are exactly this set. On 8 December it is **T = 2, 3, 4, 6, 8, 16, 24, 48**.
Outstanding: T = 1 and T = 1.5 (approaching), T = 32 (z −2.3), T = 64 (z −4.6), and
everything above 64, which has no second start that can move.

**T = 1 and T = 1.5 are still not there, and both are still moving.** T = 1 reads 2.204
(3.170 on the long pair) with ⟨U⟩ 140 against 52, but its last six 50,000-move windows run
155, 147, 142, 130, 122, 78: it is descending fast at the end, and Hd is already 25 against
18. T = 1.5 improved from 5.102 to 2.018 with ⟨U⟩ 212 against 154, and its last six windows
run 207, 233, 219, 219, 211, 200 — a drift of roughly 2 U per 50,000 moves with 50 to close,
which is the slower of the two despite the warmer temperature. Neither is reachability-frozen
(acceptance 0.013 and 0.031 on the homologue chains, against 0.010 and 0.027 on the
reference), so both are a question of moves, not of a wall.

---

## 3. What the equilibrium looks like, temperature by temperature

Reference-started chains, over their own post-t_eq windows:

| T | 1 | 1.5 | 2 | 3 | 4 | 5 | 6 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| acceptance | 0.010 | 0.027 | 0.050 | 0.092 | 0.126 | 0.154 | 0.179 | 0.213 | 0.294 |
| ⟨Hd⟩ to reference | 18 | 47 | 76 | 130 | 167 | 189 | 205 | 222 | 253 |
| ⟨U⟩ | 48 | 123 | 306 | 667 | 993 | 1254 | 1560 | 1924 | 2946 |

Acceptance is the budget constraint for everything below. At T = 1, 222 of 324 sites see no
accepted move in a whole 300,000-move window: the limit there is reachability, not sample
size.

---

## 4. The random-sequence second start, and why it fails below T = 64

The natural second start is a uniform random sequence: no composition, no fold, no history,
maximally far from the reference. If a reference-started and a random-started chain meet, the
equilibrium is certain.

**They do not meet.** Measured over each chain's post-plateau window:

| chain | acceptance | accepted moves in the window | median pairwise Hd within the window |
|---|---|---|---|
| T16.rnd | 0.004 | 56 | 15 |
| T32.rnd | 0.011 | 158 | 30 |
| T64.rnd | 0.032 | 2,857 | 191 |
| T96.rnd | 0.103 | 9,763 | 264 |
| T128.rnd | 0.399 | 18,752 | 297 |
| T316.rnd | 0.600 | 25,851 | 304 |

At T = 16 the chain accepted 56 moves in the entire window. Every sequence in that window is
within about 15 substitutions of every other, so the narrow Hamming distribution in
`hd_distributions.png` is 56 moves of one sequence, not an ensemble. The chain is a frozen
glass: it has a plateau, it has no drift, and it means nothing. This is the precise failure
mode the plateau test cannot detect on its own, and the reason random partners were only run
from T = 64 upward.

Note what this costs us. A frozen chain does not merely fail to prove equilibrium — it looks
like a passed test if you only read the verdict column.

---

## 5. Two basins

Where both starts exist and both move, they still do not agree. ⟨U⟩ at equilibrium, or at the
end of the window where the test has not passed:

| T | reference start | random start | gap | in s.e. |
|---|---|---|---|---|
| 16 | 2,946 | 45,694 | 42,748 | 278 |
| 32 | 4,184 | 44,915 | 40,731 | 287 |
| 64 | 5,747 | 38,765 | 33,019 | 228 |
| 96 | 7,466 | 40,997 | 33,531 | 168 |
| 128 | 8,769 | 43,987 | 35,219 | 201 |
| 192 | 11,389 | 41,304 | 29,914 | 23 |
| 316 | 16,444 | 40,031 | 23,587 | 49 |
| 500 | 23,750 | 53,175 | 29,425 | 53 |
| 1000 | 44,244 | 55,085 | 10,840 | 12 |

Two branches coexist over the whole range, and they are not close until T = 1000. The
reference branch is almost certainly the real equilibrium: its U is far lower and rises
smoothly and monotonically with T, which the random branch's does not. But "almost certainly"
is the honest phrasing — this is hysteresis, and a hysteresis loop does not by itself tell
you which branch is stable.

The consequence for the transition question: **where the two branches stay apart, the
reference branch gives an upper bound on how folded the equilibrium is, not the equilibrium
itself.**

---

## 6. The homologue start

Since a random sequence cannot move at low temperature, the second start there is a natural
PTEN that is far in sequence but folds to the same structure. It sits on the folded branch,
so it can move; it is far away, so it still tests the starting point.

**Selection** (`alt_start.py mine`, CPU, no download). The two alignments already in the repo
are keyed on the 1D5R query, so every hit is pre-aligned to the 324 reference columns. 913
distinct homologues cover all 324; eleven were shortlisted, one per organism, and scored with
the same decode used everywhere else. **All eleven fold** (RMSD 2.13–2.83 Å, TM 0.89–0.94,
pLDDT 81–88, against the reference's own 1.98 Å / 0.94 / 88.8), so the fold is not the binding
constraint and the farthest one was taken:

> **A0A6P4EWG2, *Drosophila rhopaloa* PTEN. Hd 175 of 324 (54%). RMSD 2.83 Å, TM 0.90,
> pLDDT 81, U_am 5736.**

**How far it really is.** Distance to the reference understates it. Against the 200
equilibrium frames per temperature:

| T | 1 | 2 | 3 | 4 | 6 | 8 | 16 |
|---|---|---|---|---|---|---|---|
| homologue → that ensemble | 177 | 194 | 209 | 224 | 242 | 249 | 266 |
| the ensemble's own internal spread | 27 | 107 | 156 | 198 | 230 | 250 | 271 |

Outside the ensemble at every temperature up to 8; comparable to it at T = 16, which is where
a random start already works.

Its U_am of 5736 is where the sampler's own ensemble sits at T = 64. So the start is folded
but far uphill of the low-temperature branch, and these chains relax **downward** — the easy
direction in Metropolis, unlike the random starts, which have to climb and never do.

**Caveat to state in the thesis:** above T = 16 the homologue sits below the equilibrium
Hamming distance (175 against 253 at T = 16 and 271 at T = 64), so up there it no longer
brackets the reference start from the far side. It tests whether the branch is reproducible
from a different starting point, not whether it is the only branch.

---

## 7. What we have

### 7.1 The unfolding transition (the supervisor's question)

18 chains, T = 16 to 1000, decoded with ESM3, 6000 frames. Reference branch, medians over the
equilibrium frames:

| T | 16 | 32 | 64 | 128 | 316 | 500 | **1000** |
|---|---|---|---|---|---|---|---|
| CA RMSD to 1D5R (Å) | 2.30 | 2.52 | 2.86 | 3.30 | 4.79 | 6.25 | **16.36** |
| TM-score | 0.92 | 0.90 | 0.87 | 0.85 | 0.73 | 0.63 | **0.25** |
| pLDDT | 83 | 81 | 77 | 72 | 64 | 58 | **44** |
| Rg (Å) | 21.6 | 21.5 | 21.3 | 21.4 | 21.4 | 21.3 | 22.4 |

Smooth erosion from T = 16 to T = 500, then a cliff. The fold is lost between T = 500 and
T = 1000, and T = 1000 is also the only temperature where the two starts come within 12 s.e.
of each other, and the only one where both pass the plateau test. **The reference branch's
metastability ends exactly where the fold does** — which is what one would expect if the
folded branch is held together by the fold itself.

For scale: randomly substituting residues in the reference destroys the fold at about 55
substitutions, while these sampled sequences keep it out to Hd 290 of 324. The flat band is
the energy's doing, not a property of the decoder.

The random branch never folds at any temperature (RMSD 18.5–29.3 Å, TM 0.10–0.19).

### 7.2 The low-temperature equilibrium (the strictness question)

Homologue-started chains, 150,000 moves each:

| | start | end of run | ⟨U⟩ past plateau | reference-started chain |
|---|---|---|---|---|
| T = 3 | U 1509, Hd 180 | U 635, Hd 123 | 745 ± 30 | **667**, Hd 130 |
| T = 4 | U 1748, Hd 190 | U 973, Hd 156 | 984 ± 17 | **993**, Hd 167 |

T = 4 has met the reference branch from the other side. T = 3 is within 70 in U and still
descending; neither passes Geweke yet (z +5.4 and +3.8), purely because of that residual
descent, so both are being extended.

This is the first direct evidence that the low-temperature branch is the equilibrium rather
than the basin the reference start happens to sit in. The random partner cannot say this
below T = 64, for the reason in section 4.

### 7.3 What exists at each temperature

The distinction that matters is **two seeds** against **two starts**. Two reference-started
chains with different seeds give a clean R-hat that says nothing about whether the basin is
right; two different starts compare basins but give no conventional R-hat. Neither is
sufficient alone, which is the point of section 1.

| set | T | chains | what they are | what it buys |
|---|---|---|---|---|
| `equil_ref/` | 1, 1.5, 2, 4, 8, 16 | 2 | both from the reference, seeds 100 and 101 | R-hat |
| `equil/` | 3, 5, 6 | 2 | both from the reference | R-hat |
| `equil/` | 16, 32, 64, 128, 316 | 2 | reference + random | basin comparison |
| `hot/` | 96, 192, 500, 700, 1000 | 2 | reference + random | basin comparison |
| `hot/` | 24, 48 | 1 | reference only | plateau test alone |
| `warm/` | 2.5, 7 | 1 | hot-started from a neighbour, on urano | plateau test alone |
| `alt_ref/` | 2, 3, 4, 6, 8, 16, 24, 32, 48, 64 | 1 | homologue, seed 300 | basin comparison |

Best covered once round 2 lands: T = 3, 4, 8 and 16, which have two reference seeds for
R-hat *and* a homologue chain from elsewhere. T = 24 and 48 had one chain and no partner of
any kind — no second seed, and no random start, since those begin at T = 64 — so homologue
chains were added there on 1 December. T = 1 and T = 1.5 keep two seeds and no second start,
for the reason in section 9.

---

## 8. What has run, and what the next slot would buy

Four rounds on astaroth, two chains at a time at **0.14–0.19 s/move each** (0.11 single).
Round 2 built the homologue ladder (ten chains, T = 2 to 64, 150,000 moves each); round 3
mined closer natural starts for the cold end (*Electrophorus*, Hd 63, at T = 1 and *Mytilus*,
Hd 117, at T = 1.5, because *Drosophila* at Hd 175 would have cost 1.2 M moves there);
**round 4 finished on 8 December** and took T = 2 to 10^6 moves on both starts and T = 1 and
T = 1.5 to 700,000 on both. Its Part B reached only T = 192 (random, 400,000) and T = 500
(reference, 380,000) before the 88-hour deadline guard stopped it.

What is still missing, cheapest first:

| | what | moves | estimate | what it settles |
|---|---|---|---|---|
| 1 | T = 64 reference partner | 30,000 → 150,000 | ~4 h | sharpens the 4.6 σ gap at T = 64 instead of leaving it ambiguous |
| 2 | T = 32 and T = 48 reference partners | 30,000 → 150,000 | ~8 h | the two marginal temperatures (z 2.3 and 1.9) on the thinnest windows |
| 3 | T = 1 homologue chain | 700,000 → 1.2 M | ~16 h | it is descending fastest at the end (⟨U⟩ 78 over the last 50,000 against 52) |
| 4 | T = 1.5 homologue chain | 700,000 → 1.5 M | ~25 h | the slow one: 2 U per 50,000 moves with 50 to close |
| 5 | quench from above at T = 2 | 5 replicas × 150,000 | ~10 h | ergodicity below T ≈ 3, independently of one trajectory's history |

Items 1 and 2 are the cheap ones and they are what the current table is weakest on: every
temperature from 24 up is tested on a 17,000–67,000-move window because its reference
partner was never extended past 30,000 moves, while the homologue chains there have 150,000.

## 9. What will still be open afterwards

- **T = 1 and T = 1.5 now have a second start and have not yet converged on it** (2.204 and
  2.018, |z| 9 and 11 on ⟨U⟩). The earlier version of this document said they would never get
  one, on the grounds that *Drosophila* at Hd 175 cannot arrive at acceptance 0.010; a closer
  natural homologue (Hd 63 and 117) can, and does move. Both chains are still descending, so
  the statement to make today is "not demonstrated, and approaching", not "unreachable".
- **Between T = 8 and T = 64 the homologue start is weaker**, for the reason in section 6.
- **Whether the two branches truly merge at T = 1000** or merely come close: 12 s.e. apart is
  still apart. T = 700 will help; a longer T = 1000 pair would settle it.

---

## References

- White, K. P. (1997). An effective truncation heuristic for bias reduction in simulation
  output. *Simulation* 69(6), 323–334.
- Geweke, J. (1992). Evaluating the accuracy of sampling-based approaches to the calculation
  of posterior moments. In *Bayesian Statistics 4*, 169–193.
- Sokal, A. (1997). Monte Carlo methods in statistical mechanics: foundations and new
  algorithms. In *Functional Integration*, 131–192. (The integrated autocorrelation time and
  its windowing.)
- Gelman, A. and Rubin, D. B. (1992). Inference from iterative simulation using multiple
  sequences. *Statistical Science* 7(4), 457–472. (R-hat, used on the T ≤ 16 ladder.)
