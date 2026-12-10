# U_am vs RMSD: pooled, per temperature, against Hamming distance, with random sequences

2026-12-10. Script: `softmax/monte_carlo/uam_vs_rmsd.py` (CPU, reads frames that were already scored).
Figures and CSV tables: `softmax/monte_carlo/energy_rmsd/uam_vs_rmsd/` (copies here).

## Data

- **Sampled frames: 4999 from 31 chains, T = 1 to 1000** (T = 700 is missing; see the GPU step below).
  - The ladder (T = 1 to 16, last 20 % of each chain, 200 frames per chain) comes from `energy_rmsd/scores.csv`.
  - The hot sweep (T = 16 to 1000, reference-started chains) comes from `pten1d5r_study/hot/scores.csv`. Only frames past each chain's MSER plateau are kept: 1412 of 2000.
- **Equilibrium class per temperature**, from the 12-08 table and the 12-09 push:
  - *Converged*: T = 1, 2, 3, 4, 6, 8, 16, 24, 32, 48, 64. These are filled markers and black titles.
  - *Single start*: T = 2.5, 5, 7.
  - *Open*: T = 1.5.
  - *Metastable reference branch*: T ≥ 96.
  - Everything that is not converged is drawn hollow or with a red title, and is left out of the "converged" numbers.
- **Random sequences:**
  - 380 controls (`energy_rmsd/controls_scores.csv`): random N-point mutants at 18 levels from N = 10 to 324 (20 each), plus 10 uniform-random and 10 shuffled sequences.
  - 413 frames from the hot sweep's random-start chains.
- **Two RMSD targets:**
  - `rmsd_xtal` is the RMSD to the 1D5R crystal.
  - `rmsd_ref` is the RMSD to the reference sequence's own decode. It is non-circular and has 4 to 5 times the range.
- **Statistics:** every number is a Spearman rho. Its 95 % CI is a moving-block bootstrap inside each chain (blocks tau_U long), because the frames are closer together than tau.

## Results

### 1. Pooled (`1_pooled.png`)

| target | rho(U_am, RMSD), converged T | all T | partial given Hd | rho(Hd, RMSD) |
|---|---|---|---|---|
| rmsd_xtal | **+0.76** [0.75, 0.78] | +0.80 | **+0.09** [0.05, 0.12] | +0.76 |
| rmsd_ref | **+0.95** [0.95, 0.96] | +0.96 | **+0.32** [0.27, 0.36] | +0.95 |

The pooled correlation is large, but Hamming distance alone gives the same value. What U_am adds beyond distance is small against the crystal (+0.09) and real against the reference decode (+0.32).

### 2. Per temperature (`2_per_T_rmsd_xtal.png`, `2_per_T_rmsd_ref.png`)

- **T ≤ 8:** against the crystal, rho is between −0.10 and +0.19, and every CI except T = 5 and T = 7 (both single-start) includes 0.
- **T = 16 to 64:** rho is −0.01 to +0.36.
- **T ≥ 96 (metastable branch):** rho is +0.26 to +0.53.

What rho follows is the RMSD's own spread inside the temperature:

| T | IQR of rmsd_xtal |
|---|---|
| 1 | 0.05 A |
| 8 | 0.17 A |
| 64 | 0.45 A |
| 500 | 1.5 A |

At T ≤ 8 that spread is the same size as the decode's own noise: the 2-step against 8-step decode shift was 0.05 A on 2026-11-24. Inside a cold temperature, there is nothing left for any energy to rank. This is the ceiling effect reported in energy_rmsd.pdf.

### 3. Against Hamming distance, temperatures pooled (`3_rho_vs_hd.png`)

**The correlation does not get worse with distance. It gets better.**

- Inside 20-wide Hd bins, rho stays between −0.2 and +0.3 out to Hd 260.
- It then jumps to +0.6 to +0.9 for Hd 260 to 324.

The bottom strip of the figure shows why: the last bins are where T = 16 and T = 1000 sit in the same bin.

### 4. Against Hamming distance, per temperature (`4_rho_vs_hd_per_T.png`)

**Marco's bias is real, but it points the other way: it inflates the far-distance correlation.**

In the Hd 260 to 280 bin:

| | rho vs crystal |
|---|---|
| all temperatures pooled | +0.60 to +0.71 |
| T = 16 | +0.16 |
| T = 24 | +0.15 |
| T = 32 | +0.13 |
| T = 48 | +0.37 |
| T = 64 | −0.01 |
| T = 96 | +0.16 |

The pooled jump is produced by mixing temperatures: at a fixed Hd, hotter frames have both higher U and higher RMSD. It is not a property of any single ensemble. Inside one temperature, rho does not fall with Hd. Across temperatures, it rises slowly, tracking the RMSD's range.

### 5. With random sequences (`5_with_random.png`)

| set | pooled rho vs crystal | given Hd |
|---|---|---|
| sampled only | +0.80 | +0.09 |
| random only | +0.70 | +0.65 |
| sampled + random | +0.86 | +0.66 |

- **The partial jumps from +0.09 to +0.66 once random sequences are included.** At a fixed distance, U_am separates the sequences that leave the fold from those that keep it.
- The jump is concentrated at **Hd 100 to 160**, where random mutants cross their folding midpoint (N50 = 55, none folded from 105 up):
  - sampled + random: rho +0.67 to +0.88
  - sampled alone: −0.33 to +0.17
- **Among random mutants alone, at a fixed distance, rho is +0.76 to +0.90.** U_am ranks which random mutants unfold, not just how far away they are. This is new; it was not in energy_rmsd.pdf, which only had the AUC = 1 separation between random and sampled.

## Considerations

1. **About the supervisor's worry.** Both of these hold:
   - The ESM3 decode does not become uninformative far from the reference. It still puts unfolded random sequences at 20 A or more, and sampled sequences at Hd 268 at 2.3 A.
   - U_am's agreement with RMSD increases with distance.

   The weak correlations are at small distance and low T, and the reason is that there is no structural variation left to predict. The decode is not failing there.
2. **Quote the conditional numbers, not the pooled +0.76 / +0.95.** Those are Hd in disguise. Use the per-T table, or "given Hd" with the random controls included.
3. **Crystal RMSD against own-decode RMSD.** The crystal target has a floor at about 2.0 A, which is the reference's own decode error. That floor flattens every cold temperature. rmsd_ref has no floor, and it is the better target for an energy defined against the reference.
4. **N_eff is small.** It is 10 to 100 independent samples per chain, so a per-T rho of ±0.15 is within noise. The block-bootstrap CIs account for this; plain p-values would not.
5. **T ≥ 96 is the metastable reference branch.** The random-start branch sits 23 000 to 43 000 higher in U until T = 1000. Those per-T values describe that branch, not the equilibrium ensemble.

## Optional GPU top-up (about 5 min of card time)

`energy_rmsd/extra_frames.tsv` holds 1300 frames, already replayed in the cloud:

- the homologue-started chains at T = 2, 3, 4, 6, 8, 16, 24, 32, 48 and 64 (an independent start at every converged temperature, 100 each);
- T = 700, reference and random start, which fills the unfolding gap;
- a late T = 1 window at 595k to 700k moves.

`uam_vs_rmsd.py` picks up `extra_scores.csv` automatically once it exists. The commands are in the thread.
