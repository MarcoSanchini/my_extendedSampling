# The differentiable energy that best reproduces Zambon's contact energy

Script `monte_carlo/foc_match.py` (`single` / `combo` / `bounds` / `figure`), figure
`docs/figures/foc_match.png`, table `energy_rmsd/foc_single.csv`. CPU only, 675 frames of
`energy_rmsd/all_energies.csv` merged with the 486 grid columns of `sigref_scores.csv`:
525 sampled frames spanning T = 1 to 1000, 75 natural homologues, 75 random mutants.

## The question and the metric

The target is `FoC`, the paper's own energy, computed on the deterministic argmax decode:

    FoC = sum_{|i-j|>2} |C_ij - C^r_ij| / sum_{|i-j|>2} (C_ij + C^r_ij)

A candidate must be differentiable in the model's inputs, so that it can later drive a
gradient-informed move. Linearity against FoC is free (any monotone re-reading of an energy
linearises its mean relation and changes no ordering), so what is scored is the **scatter
left after the candidate is given its best monotone re-reading**:

    fit on the training folds:  log FoC ~ a + sum_k b_k log U_k,  then isotonic calibration
    S = sd of the residual on the HELD-OUT fold, in natural-log FoC units

`exp(S)` is the multiplicative error on FoC: S = 0.14 means a typical candidate pins FoC to
about +-15%. The folds are whole temperature blocks, plus the naturals and the randoms as
two further folds, so a form is only credited if it carries off the temperatures it was
fitted on. `sum_k b_k log U_k` is a product of powers of differentiable energies, so every
fitted combination is itself differentiable.

## Result: nothing beats U_am

| energy | S (held out) | S (in sample) | rho with FoC |
|---|---|---|---|
| `U_cm`, the same contact map, **not differentiable** | **0.020** | 0.011 | +0.9999 |
| best single differentiable form, `am_q0.5_f0.003_p2` | 0.1411 | 0.1053 | +0.9898 |
| **`U_am`, the sampler's present energy** | **0.1415** | 0.1015 | +0.9909 |
| `g(U_am)` (the logrev re-reading; monotone, so identical) | 0.1419 | 0.1015 | +0.9909 |
| deadband at tau = 0, k = 300 | 0.1427 | 0.1016 | +0.9909 |
| best 4-term product of powers | 0.1353 | 0.1007 | — |
| `U_D`, the decode's own CA distance map (not differentiable) | 0.2362 | 0.1553 | +0.9815 |
| `U_slogit_centred` | 0.3195 | 0.1708 | +0.9758 |
| `U_pll` | 0.8274 | 0.5120 | +0.8583 |
| `Hd` | 0.8628 | 0.6098 | +0.8018 |
| `U_potts` | 1.1577 | 0.8894 | +0.1006 |

The best single form is a **sharpened U_am**: the squared difference of soft thresholds on
the attention map, `sum_ij |sigma((A_ij - x0)/a) - sigma((A^r_ij - x0)/a)|^2` with x0 at the
reference's median entry (0.0005) and a very sharp width a = 0.00028. Its advantage over
U_am is 0.0004 +- 0.003: **nothing**. A paired bootstrap over frames puts the 4-term
combination's gain at -0.0063 with 95% CI [-0.0139, +0.0018], also consistent with zero, and
it costs three extra terms and a second object (the structure logits).

The honest statement is therefore: **of everything differentiable that this project can
compute, U_am is already the best match to FoC, and the gap to FoC's own sibling U_cm
(0.14 against 0.02) is not closed by any change of functional form.**

## Three bounds that say why

1. **No reference-free pairwise form can do it.** Any `U = sum_ij f(A_ij)` with f entirely
   free is a free weight per bin of the stored 402-bin attention histogram, so the best
   possible one is a ridge fit on those bins: **S = 0.300**, twice U_am's error. The anchor
   is doing the work, not the shape of f. (The attention mass is also conserved to 0.1%
   across the whole range, which is why FoC's normalisation, rebuilt here as
   `sigref / (soft count + soft count of the reference)`, changes S by less than 0.002.)

2. **No reweighting of the deviation magnitude can do it.** The deadband energy at threshold
   tau is `sum (|delta| - tau)_+^2`, and every convex even function of the deviation is a
   non-negative mixture of those, so the seven taus span that whole family. The best mixture
   gives **S = 0.189** on the attention deviation (0.343 on the centred logits, 0.377 on the
   log-probabilities) against U_am's 0.1427 under the same machinery. The plain squared log
   difference is already the best member of its own family.

3. **The missing information is the threshold, not the attention map.** Give the fit the
   decode's own geometry -- all three distance-map energies, the RMSD and the pLDDT, which
   are not differentiable and are therefore out of bounds as energies -- and it reaches only
   **S = 0.2615**; add U_am, the logits and the Hamming distance on top and it reaches
   **0.1645**, still worse than U_am alone. Only `U_cm`, read off the same binary contact
   map, gets to 0.020. What FoC knows that nothing else knows is **which pairs sit within a
   fraction of an angstrom of the 8 A cutoff** -- a discrete readout of one decode, not a
   smooth function of any continuous summary of it.

## What this means for the thesis

- There is no better differentiable stand-in to switch to. U_am is it, and the November and
  December verdicts stand unchanged.
- The remaining 0.14 is a property of the thresholded definition of FoC, not a deficiency of
  the attention map: the decode's own distance map does worse. If a closer match is wanted,
  the route is not a new function of A or of the structure logits, but a **soft contact map
  on a predicted distance map** -- a model with a distance head, whose sigmoid of
  (8 A - D_ij) reproduces FoC by construction and is differentiable. ESM3's structure head
  emits tokens, not distances, so that route needs a different predictor (ESMFold's distogram
  is the obvious one, and it is what the paper uses).
- One figure detail worth keeping: in the `U_am` panel of `foc_match.png` the natural
  homologues sit on their own branch above the sampled cloud at the same FoC, while in the
  `U_cm` panel they are on the common line. The typicality gap is visible as a deviation from
  the paper's own energy, at matched FoC.

---

# Addendum, 17 December: new energies, and one that works

The bounds above rule out a whole class at once: **every energy this project has built is
elementwise**, a sum over pairs of a function of `(A_ij, A^r_ij)`, and no such form beats
U_am. So the new candidates below all break elementwise-ness.

Pilot set: the 16 full attention maps already stored in `energy_rmsd/curve_maps_all.npz`,
which carry their own contact maps, so FoC is exact and no GPU pass is needed. They are
sampled frames tiling U_am from 33 to 56436 (Hd 13 to 306). The metric is the same scatter
in log-FoC units, fitted as a power law because 16 points will not support an isotonic fit.
U_am scores **0.2176** on this set.

| new form | scatter | worst leave-one-out |
|---|---|---|
| **spectrum, band 3 removed, top 80 eigenvalues** | **0.0666** | 0.0690 |
| **spectrum, band 3 removed, top 40** | **0.0692** | 0.0715 |
| spectrum of the raw map, top 20 | 0.0871 | 0.0899 |
| spectral moments tr(A^m), m = 2..8 | 0.1147 | 0.1185 |
| U_am restricted to the reference's contacts | 0.1620 | — |
| *U_am* | *0.2176* | *0.2249* |
| U_am with the near-diagonal band removed (control) | 0.2176 | — |
| APC-corrected elementwise U_am (control) | 0.2265 | — |
| soft contact map on A, with FoC's normalisation | 0.208–0.244 | — |
| sequence-separation weighted U_am (|i−j|, |i−j|²) | 0.228–0.233 | — |

**The two controls are the point.** Removing the near-diagonal band changes U_am by nothing
(0.2176 to 0.2176) and the APC correction changes it by nothing (0.2265). What moves the
number by a factor of three is taking a **global** property of the matrix instead of a sum
over its entries. The spectrum is invariant to exactly the row and column tilts that
`uam_dilemma.tex` section 11 identified as most of what U_am counts, and the leading
eigenvalues are the coherent, collective part of the map — which is what a contact map is
made of. The bottom of the spectrum carries nothing (top 20: 0.087, bottom 20: 0.198).

Both forms are in `code/utils/energies.py`:

- `compute_U_spectral(am, ref_am, band=3, k=40)` — `torch.linalg.eigvalsh`, differentiable,
  5.7 ms on CPU for L = 324 and far less on the GPU, against 112 ms for the forward pass.
  Non-smooth only where two eigenvalues cross exactly.
- `compute_U_spectral_moments(am, ref_am, band=3, mmax=8)` — the relative deviations of
  `tr(A^m)`, which are polynomials in A, so smooth everywhere and cheaper (2.2 ms, matrix
  products only). `tr(A^m)` is the weighted number of closed paths of length m in the
  attention graph, so this charges for a change in the map's loop structure. Worse than the
  eigenvalues on the pilot (0.115) but worth carrying as the smooth fallback.

**The figures.** `foc_match.py pilot` recomputes the whole table above from
`curve_maps_all.npz` in a few seconds and writes both:
`docs/figures/foc_spectral_vs_foc.png` puts every candidate against FoC on log-log with its
fitted power law, which is the picture the scatter number measures, and
`docs/figures/foc_spectral_vs_rmsd.png` puts the same candidates against the decode deviation
with FoC itself as the first panel, the project's usual reading. In the first figure the two
spectral panels are visibly on their line while U_am's cold end bends off it: U_am's slope
against FoC is 2.18, the spectrum's is 3.47, and the extra steepness is what buys the
tightness at the cold end, where the sampling happens.

**Caveat, and why the GPU pass is needed.** 16 frames, all sampled, chosen to tile U_am
evenly, out to FoC 0.84 where the fold is gone. The ranking is stable under leave-one-out and
holds on both halves of the set (the cold half: 0.095 against U_am's 0.257), but a factor of
three on 16 points is not a measured result on 675. `foc_match.py score` scores the whole
family over `forms_frames.tsv` in one attention forward per frame, writes
`energy_rmsd/newforms_scores.csv`, and `load()` picks that file up automatically, so
`single` / `combo` / `bounds` then answer the question on the full set with the honest
cross-validated metric.

## Still untried, and worth building if the spectrum confirms

1. **A learned contact head on the attention.** The reason a soft contact map on raw A fails
   is that A's largest entries are the chain-local band, not the contacts. A logistic head
   `P_ij = sigma(w . f_ij)` fitted once on the reference's own structure turns A into a
   contact probability, and then FoC's own formula applies to `P` directly and is
   differentiable. This is the construction that would make the stand-in exact rather than
   correlated, and the Potts couplings already show the information is there (contacts at
   AUC 0.763).
2. **Structure-logit entropy**, `sum_i H(p_i)`: reference-free, one forward pass,
   differentiable, and a direct reading of how confident the model is about the fold. Nothing
   reference-free has been tried except the supervisor's sigmoid and the pseudo-likelihood.
3. **The structure tokenizer's own latent.** ESM3's structure tokens are VQ-VAE codes, so the
   codebook embedding of the predicted distribution, `sum_k p_ik e_k`, is a continuous
   geometric vector. A squared distance there is closer to a distance-map energy than
   anything in logit space, and still one forward pass.
4. **Principal angles** between the leading eigenspaces of A and A^r — the eigenvector
   partner of the form that worked here, which the spectrum alone throws away.
