# The energy catalogue

Every energy this project has built or inherited, with its functional form and what it is for.
Companion to `docs/figures/all_energies_vs_rmsd.png`, where each of these is plotted against the
same decode deviation on the same 675 frames.

Notation, uniform throughout: `A` is ESM3's symmetrised final-layer attention map; `Z` the
structure logits (`L x 4096`), `Z~` the same with each row's mean removed (the softmax gauge),
`p = softmax(Z)`; `C` the contact map of the argmax decode (CA, 8 A) and `D` its CA distance
map; `a_i` the amino acid at site i. A superscript `r` is always the reference sequence's own
value of that object. Sums over `i <= j` are `torch.triu(..., 0)`, as `compute_U_am` has always
been.

The three criteria quoted below are the ones in `energy_forms.py`: **partial** is the Spearman
of the energy with the decoded deviation given the Hamming distance, **nat pct** is where the
natural homologues sit inside the sampled ensemble at matched Hd (50 typical, 100 an outlier at
the top), **AUC** separates naturals from random mutants at matched Hd.

## Reference-anchored, from the structure

| name | formula | what it is |
|---|---|---|
| `FoC` | sum over \|i−j\|>2 of \|C_ij − C^r_ij\|, divided by sum(C + C^r) | **Zambon 2024's own energy**: the fraction of contacts that disagree with the reference. Not differentiable (it needs a decode) and schedule-dependent if that decode is stochastic, which is the whole reason a stand-in is wanted. Here it is computed on the deterministic argmax decode. 0.58 / 98.8 / 0.615. |
| `U_cm` | sum over i<=j of (C_ij − C^r_ij)^2 | The squared, unnormalised sibling of FoC. On binary maps the two differ only by the normalisation; they rank frames identically. |
| `U_D` | sum over i<j of (D_ij − D^r_ij)^2 | The same idea on distances rather than contacts: no threshold, so no arbitrary 8 A. Better partial correlation, no power at all against random mutants. |
| `U_D_inv` | the same, weighted by 1/(1 + D^r_ij) | Long range down-weighted. |
| `U_D_contacts` | the same, restricted to pairs with D^r < 8 A | Distances, but only where the reference has a contact. |

## Reference-anchored, on the attention map

| name | formula | what it is |
|---|---|---|
| `U_am` | sum over i<=j of (log A_ij − log A^r_ij)^2 | **The sampler's energy.** A squared distance from one sequence, written as a pair energy. Differentiable, one forward pass, zero at the reference by construction. 0.580 / 100 / 0.746. Of everything differentiable it is the closest match to FoC's shape. |
| `U_sqdiff` | sum over i<=j of (A_ij − A^r_ij)^2 | The control that isolates the logarithm: the log is what gives the near-zero entries their weight. Indistinguishable from U_am on every criterion. |
| `U_rowkl` | sum over i of KL(A_i \|\| A^r_i) | The rows of A are distributions, so this is the divergence that respects that. Also indistinguishable. |
| `U_contacts` | U_am restricted to pairs in contact in the reference's decode | Those pairs carry 1–2% of U_am's magnitude and lose nothing: the signal is redundant across the map. |
| `U_sigmoid_ref` (`sigref_*`) | sum over i<=j of \|sigma((A_ij − x0)/a) − sigma((A^r_ij − x0)/a)\|^p | A **soft contact map** read off the attention: the same shape as FoC, differentiable, no decoder. Nine parameter choices all land on U_am's numbers. |
| `U_softthresh` (deadband) | sum over i<=j of [ (1/k) log(1 + exp(k(sqrt(delta_ij^2 + eta^2) − eta − tau))) ]^2, with delta = log A − log A^r | Marco's **deadband**: a soft absolute value (no kink at 0) with a threshold tau subtracted, so every deviation below tau costs nothing. Contains U_am exactly as the limit tau → 0, k → inf, eta → 0 (verified to 1e-5). Built as a **test** of the supervisor's claim that U_am's growth is a million small noisy pixels, and it refutes it: at tau = q_0.999 of |delta| only 1.7% of U_am's magnitude survives, yet the energy still ranks sequences identically (rho +0.9943 with U_am) and the structural signal is flat, 0.580 → 0.583. The small deviations are redundant with the large ones, not the thing driving the growth. The naturals-vs-random AUC does fall, 0.746 → ~0.57, so the magnitude is where that separation lives. Plotted as `U_deadband` (tau = q_0.999, k = 3, eta = 0.01). |

## Reference-anchored, on the structure logits

| name | formula | what it is |
|---|---|---|
| `U_slogit_raw` | sum over i,k of (Z_ik − Z^r_ik)^2 | U_am's form applied to the structure head instead of the attention. Keep it only to see how much the gauge carries: raw and centred differ by up to 87% per frame. |
| `U_slogit_centred` | sum over i,k of (Z~_ik − Z~^r_ik)^2 | The default: the raw form with the one meaningless direction projected out. 0.559 / 99.7 / 0.870. |
| `U_slogit_logprob` | sum over i,k of (log p_ik − log p^r_ik)^2 | Gauge-free by construction, and exactly U_am's functional form on another object. |
| `U_sigref_logit` (`sclogit_*`) | sum over i,k of \|sigma((Z~ − x0)/a) − sigma((Z~^r − x0)/a)\|^p | The soft threshold on the logits. **The width a selects the regime**: a ≈ 4.17 gives 0.584 / 100 / 0.978, a ≈ 1.39 gives 0.500 / 34 / 0.997 but saturates above 2 A. Wired into the sampler as `--lambda-sigref`. |
| `U_structure_ce` | cross-entropy of the structure head against the reference's argmax structure tokens | Built in November; beats U_am per site and on all three AUCs, loses per substitution. `--lambda-ce`. |

## Reference-free

| name | formula | what it is |
|---|---|---|
| `U_sigmoid` (`sig_*`) | sum over i<=j of sigma((A_ij − x0)/a) | **The supervisor's proposal.** A soft count of attention entries above x0 at fixed total mass, so it measures how *concentrated* the map is. Depends on the map only through the histogram of its entries, so two maps with the same histogram and different structure score the same. The sign of its correlation flips with x0. |
| `row_entropy` | −(1/L) sum over i,j of A~_ij log A~_ij | The same concentration idea, written as an entropy. |
| `sum_sq`, `mass`, `max_A` | sum A^2, sum A, max A | The other cheap summaries of the same histogram, kept as controls. |
| `U_pll` | −sum over i of log p(a_i \| s) | **Pseudo-likelihood** from ESM3's sequence head: one forward pass, differentiable, no reference. 0.215 / 1.1 / 0.998 — nearly perfect against random mutants, almost no structural signal. |
| `U_potts` | −sum_i h_i(a_i) − (1/2) sum_ij J_ij(a_i, a_j) | **Mean-field DCA** on the PTEN family (`potts.py`). The only term here that knows about coevolution: its couplings predict the reference's contacts at AUC 0.763 where U_am's own per-pair map is at chance. By construction it has no relation to the deviation (rho −0.13). `--lambda-potts`. |

## Monotone re-readings (not new energies)

| name | formula | what it is |
|---|---|---|
| `g(U_am)` (`g_logrev`) | exp(0.1216 − 0.4698 ln U_am + 0.0660 ln^2 U_am) | **U_am read as angstroms**, from the direct fit r(U_am) of 14 December. Monotone, so it changes no ordering and no rank result; it changes the *equilibrium*, because that is set by slopes. Lands on y = x against the measured deviation, median ratio 1.008. `--energy-map logrev`. |

## What the catalogue is for

Two results use the whole table at once.

1. **The deadband settles the "noise" question.** Raising tau to the 99.9th percentile of
   \|Delta log A\| removes 98.3% of U_am's magnitude and leaves a quantity that ranks sequences
   the same way (rho +0.9943 with U_am) with the same structural signal. The small deviations
   are redundant with the large ones, not noise driving the growth.

2. **Every reference-anchored energy puts the natural homologues at the top, including
   Zambon's.** At matched Hd (+-20, 70 homologues) the naturals sit at the **98.4th percentile
   under FoC** and the 100th under U_am; their energy is **2.1x** the sampled median under FoC
   and **12.3x** under U_am. So the typicality complaint is a property of the anchor, not of
   the attention map — it applies to the paper's own energy too, less violently. The only way
   out is a term with no reference in it, which is what the Potts model and the
   pseudo-likelihood are.
