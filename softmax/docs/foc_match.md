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
