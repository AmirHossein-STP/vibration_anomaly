# 37. B4: a model that reads the target's own healthy reference and predicts its healthy spectrum at another speed

**Pre-registration, written 2026-11-12, before any B4 code was run on data.** Owner's choice
after notes/36.

**Why.** notes/36 showed that the speed response of a healthy spectrum is rig-specific. One
slope averaged over bearings is the wrong correction (cross-set r ≈ 0), while a unit's own
slopes work in-sample.

**Hypothesis.** The right correction is a **function of the unit's own reference spectrum**:
rigs whose healthy spectra look alike respond to speed alike. A network that reads μ_R
(and σ_R) can learn that function from source bearings. This is the smallest
"reference-conditioned" model: the first step to M2 (WP23), and still healthy-only (no fault
labels used in training).

## 1. Model
**Inputs**, per (reference condition i, target speed v):
- μ_i, the mean log geometry-free bins at i (135);
- log σ_i (135);
- log(v_i / 1000);
- x = log(v / v_i), and |x|.

μ_i and log σ_i are standardised by the training sources' mean and sd, per bin.

**Network.**
- MLP: 273 inputs → 256 → 256 → 270, GELU, dropout 0.1.
- Outputs: Δμ (135) and Δlogσ (135). Each is multiplied by x, so the prediction at x = 0 is
  the reference itself, by construction.

**Prediction.**
- μ(v) = μ_i + Δμ;
- σ(v) = σ_i·exp(Δlogσ).

**Training (healthy only).**
- Data: the same source statistics and ordered pairs as notes/36 (`p4_transfer.condition_stats`).
- Loss: the Gaussian negative log-likelihood of the healthy windows at j under (μ(v_j), σ(v_j)).
  v_j is the window's own speed (measured where it exists), and x is per window.
- Sampling: each batch draws 64 pairs, unit first (uniform over units), then a pair of that
  unit uniformly; 16 healthy windows of j per pair.

**Fixed settings, no tuning:**
- AdamW, lr 1e-3, weight decay 1e-4;
- 3000 steps;
- last-step weights;
- 5 seeds (0–4).

**Scoring** a target CG fold, via the `adjust` hook in `p4_baselines.score_fold`:
- μ_R = `fit_baseline(ref).mu` and σ_R = `.sd` (the same numbers v1.1 uses);
- v_R = the median reference speed;
- per test window: z = (log bins − μ(v)) / σ(v), and score = max z;
- threshold = the conformal quantile (α = 0.10) of the cross-fitted reference scores, unchanged.

## 2. Folds, sources, gate
- **Folds and sources:** the CG folds and leave-one-group-out sources of notes/36 §2
  (18 sets, 13 groups). The held-out group's healthy data is never seen in training.
- **Reference rows:** the floor (v1.1 CG), B3 (notes/36), and the oracle (SC over c ≠ R).
- **Metrics:** notes/36 §3, as 5-seed means; sd reported.
- **Gate:** notes/36 §3 unchanged:
  1. mean CG worst-unit FA ≤ 0.15;
  2. CG AUC ≥ v1.1's − 0.01 (0.769);
  3. no set's CG FA worse than v1.1's by more than 0.05.

## 3. Readings
| outcome | meaning |
|---|---|
| B4 passes | Reading the reference transfers it across speed, where an average correction could not. B4 becomes the v1.2 calibration; M2 builds on it (adds fault supervision and typing) |
| B4 beats B1/B3 on FA but fails the gate | Partial: the reference carries information about the speed response, but too little at 135 bins x ~70 units. More units (Tier 2) or richer input (aligned view) next |
| B4 ≈ B1 (AUC collapse) | The speed response is not predictable from the healthy spectrum at one speed. A target needs healthy data at ≥ 2 speeds (the self-calibration follow-up), and M2 must take references from several conditions |

**Sanity (must hold before reading any number):** with the network output forced to 0, the
harness reproduces the floor row exactly.

## 4. Amendment, 2026-11-12, numerical only, before any B4 number was summarised or read
The first run (`20261112-150611_p4b4`) crashed when Saarland's group was held out. The scores
were NaN: the predicted log-sd was unbounded, and Saarland's speed ratios (up to ~11×) are far
outside the other sources. No summary was written. Changes:
- the predicted change of log σ is bounded: 3·tanh(·/3), i.e. at most a factor e³ ≈ 20;
- gradient-norm clipping at 1.0;
- a non-finite training loss stops the run.

Everything else is unchanged.

## 5. Amendment 2, 2026-11-12: training length, set on synthetic data only, before any real B4 number
**What the synthetic test showed** (`tests/test_p4_b4.py`; 12 source units, two rig types with
opposite speed responses). The network **overfits the few source units** as training goes on.
The predicted healthy mean at the far speed has

| steps | mean error | max error |
|---|---|---|
| 300 | 0.04 | 0.14 |
| 1000 | 0.08 | 0.28 |
| 3000 | 0.14 | 0.83 |

The per-bin noise is 0.15. At 3000 steps the CG FA is therefore 1.0.

The real bank has about 22 source units with healthy data at ≥ 2 conditions: the same regime.

**Change.** Steps 3000 → **500** (`p4_b4.STEPS`). Synthetic CG FA over seeds 0–2 is 0.17,
0.11 and 0.22.

**Caveat.** The conformal threshold is set at R, where no prediction is made, so it does not
include the transfer's own error. This is a known weakness of B4 as designed. M2 should
calibrate on transferred scores instead.

## 6. Amendment 3, 2026-11-12: empty bins, before any real B4 number
**What happened.** The second run stopped with a non-finite training loss, with Saarland's
group held out.

**Cause: empty geometry-free bins.** The healthy sd of some bins is ~1e-12.

| set | empty bins (condition × bin) |
|---|---|
| DLR | 288 |
| UPM a/b | 168 each |
| UPM c | 22 |
| DIRG | 58 |
| Saarland | 8016 |

- **At low speed** (60–200 rpm), a 0.1-order bin is narrower than the 1 Hz resolution of a
  1 s window.
- **At high speed** (DIRG), the top orders lie above the 6 kHz Nyquist limit.
- **Effect on v1.1.** Under a condition gap, a bin that is empty in the reference and gets
  energy at the test speed has an astronomically large z. That is probably most of v1.1's
  FA = 1.0 on DLR, UPM and Saarland: a resolution artefact, not a change of spectral shape.

**Changes:**
1. **B4 training loss:** bins empty at either end of a pair are left out of the NLL.
2. **New reported variants.** For `floor_mask` and `B4_mask`, bins whose reference sd is
   below 1e-4 are left out of the max z.
   - They are reported next to the pre-registered rows.
   - The pre-registered gate still compares **B4 with v1.1 unmasked**.
   - B4_mask is compared with floor_mask.
   - If the mask matters, a fix to v1.1 for low-speed use gets its own pre-registration.

## 7. Result (2026-11-12, run `20261112-152728_p4b4`; `outputs/p4/b4/report.md`)
**Sanity.** With the correction forced to zero, the harness reproduces v1.1 on all 18 sets.
Seed sd: 0.014 AUC, 0.011 worst-unit FA.

| CG, 18 sets, leave-one-group-out | AUC | FA / worst-unit FA |
|---|---|---|
| oracle (SC at c) | 0.879 | 0.054 / — |
| v1.1 | 0.779 | 0.330 / 0.455 |
| B3: threshold transfer (notes/36) | 0.748 | 0.212 / 0.269 |
| **B4: reads the reference** (pre-registered) | **0.665** | **0.509 / 0.599**: FAIL, worse than v1.1 |
| v1.1 + empty-bin mask | 0.735 | **0.128 / 0.233** |
| B4 + empty-bin mask | 0.700 | 0.393 / 0.525 |

**Readings.**
1. **B4 fails, in the "B4 ≈ B1" row of §3.**
   - It cannot predict a unit's healthy spectrum at another speed from its spectrum at one
     speed, with ~20 source units.
   - It adds alarms where v1.1 had few: SQV, SDUST, Ottawa 2018, UOS.
   - The transferred reference is wrong by more than the conformal threshold (set at R)
     allows: the weakness noted in §5.
   - **With today's bank, a single-speed healthy reference cannot be carried to other speeds
     by learning: not as an average (B1), not by reading the reference (B4). Only partly by
     moving the threshold (B3).**
2. **The empty-bin artefact is real, and it is a v1.1 defect at low speed.**
   - Masking bins that are empty in the reference removes most of the CG false alarms
     (DLR 0.68 → 0.01, UPM 1.0 → 0.0, Saarland 0.79 → 0.03; mean FA 0.33 → 0.13).
   - On those same sets, AUC falls (DLR 0.97 → 0.41, Saarland 0.68 → 0.56). Their high CG
     AUC came from the artefact: faulty windows lit up empty bins a little more than healthy
     ones did.
   - The SC numbers (reference at the test speed) are unaffected, because both sides share
     the empty bins.
   - **Proposed v1.1.1:** mask empty reference bins, or use resolution-aware bins (a window
     length or bin width set from the speed). It needs its own pre-registration and a parity
     check on the original sets.
3. **For M2.**
   - References from **several** conditions in each episode.
   - The threshold calibrated on **transferred** scores, not at R.
   - Inputs that are resolution-aware, so a bin is never empty.
   - The deciding constraint is data: about 20 source units have healthy data at ≥ 2
     conditions. That favours the self-calibration route: a target recorded healthy at
     ≥ 2 speeds estimates its own speed response (notes/36 diagnostic).
