# 36. WP25-A: learning how a healthy bearing's spectrum moves with speed

**Pre-registration, written 2026-11-12, before any transfer model was fitted or
scored.** Motivation: notes/35. Under a condition gap, v1.1 keeps much of its
ranking, but its threshold breaks: CG FA is 0.33 over 18 sets, and PU at
900 → 1500 rpm falls below chance. The target has healthy data at the reference
condition R only.

**The question.** Can the way healthy geometry-free spectra change with speed
be learned from **other** bearings, and carried to the target?

## 1. What is learned
**Statistics.** For every unit in the bank with healthy windows at ≥ 2
conditions:
- per condition c (≥ 9 healthy windows): the mean m_c and log-sd s_c of the
  log geometry-free bins (`method.log_lines`, 135 bins);
- the median window speed v_c (rpm; per-window measured speed where it exists);
- all healthy windows (both halves) are used. These are **source** statistics,
  so no fold split applies.

**Pairs.** Every ordered pair (i, j) of conditions of one unit gives
- x = log(v_j / v_i),
- Δm = m_j − m_i,
- Δs = s_j − s_i.

**Weights.** Each unit's pairs carry total weight 1, so Saarland's 64
conditions do not dominate.

**B1: per-bin log-speed slopes.**
- Δm_b = a_b·x and Δs_b = c_b·x, by weighted least squares through the origin.
  No ridge; 270 numbers.
- Applied to a target CG fold:
  - the reference baseline (`fit_baseline` on R's first halves) gives μ_R, σ_R;
  - a test window at speed v uses μ = μ_R + a·x and σ = σ_R·exp(c·x), with
    x = log(v / median v_R);
  - score = max z, as in v1.1;
  - threshold = the conformal quantile (α = 0.10) of the cross-fitted reference
    scores, unchanged.

**B2 (load term) is dropped before fitting.** Loads are on different,
non-comparable scales across sets: N, kN, W, HP levels, force classes.

**B3: threshold-only transfer.**
- z is not changed. For every source pair (i → j) take
  - thr_i, the conformal threshold of the cross-fitted healthy windows at i;
  - q_j, the 0.90 quantile of healthy max z at j scored against i.
- Fit y = log(q_j / thr_i) = k1·x + k2·|x|, by weighted least squares.
- On the target: thr(v) = thr_R·exp(k1·x + k2·|x|), with x per window.

**B4 (small MLP).** Runs only if B1 leaves a gap to the oracle larger than
0.05 AUC or 0.05 worst-unit FA on the CG folds. A separate pre-registration is
written first.

## 2. Folds and sources
**Folds.**
- The CG folds of `p4_baselines.py` (notes/34 §2–4): 14 new sets plus CWRU,
  PU, HUST and Ottawa 2018.
- The same R, halves, caps (3000, seed 0) and rng sequence. With a = c = 0
  (B1) or k = 0 (B3), the harness must reproduce notes/35's CG numbers
  exactly. That is the sanity row.

**Sources.** Leave-one-group-out with the groups of notes/33 §2:
- G01 cwru, G02 pu, G03 SpectraQuest family (ottawa_2018, mafaulda, sqv),
  G06 hust;
- uos_a/b/c together, upm_a/b/c together;
- every other set alone.

The transfer for a held-out group is fitted on all other groups only.

**Reference rows.**
- Floor: CG v1.1.
- Oracle: SC (the true healthy reference at the test condition), over the same
  c ≠ R.

## 3. Metrics and gate
**Metrics.** As notes/35: AUC (all faults), FA at the threshold, worst-unit FA
and recall. Mean over conditions, then units, then sets, over all 18 sets.
Real-damage subset: none of the 18 has real damage in CG except PU's real
codes, which are reported apart.

**Gate.** A variant becomes the **v1.2 calibration** (and M1's baseline) if
all three hold:
1. mean CG worst-unit FA ≤ 0.15 (v1.1: 0.455);
2. mean CG AUC ≥ v1.1's CG AUC − 0.01 (v1.1: 0.779);
3. no set's CG FA worse than v1.1's by more than 0.05.

If both B1 and B3 pass, the one with the lower worst-unit FA is taken. Ties
within 0.01 go to B3, the simpler one.

## 4. Readings
| outcome | meaning |
|---|---|
| B1 passes | Healthy spectra shift with speed in a way shared across bearings, so the reference can be carried. M1/M2 must beat v1.1 + B1, not v1.1 |
| only B3 passes | Only the score's scale is shared; the threshold can be carried but not the spectrum |
| neither | The speed effect is bearing-specific at this resolution, which argues for M2 (a model reading the reference), or for more conditions in the target's reference |
| B1 and B3 both fail on PU but pass elsewhere | PU's 900 → 1500 rpm gap (×1.67) is outside what the bank teaches; report the speed-ratio range per set |

## 5. Result (2026-11-12, run `20261112-150057_p4wp25`; `outputs/p4/wp25/report.md`)
**Sanity.** The floor row reproduces notes/35's CG numbers exactly (AUC 0.779,
FA 0.330 / worst 0.455).

| variant (CG, leave-one-group-out, 18 sets) | AUC | FA | worst-unit FA | gate |
|---|---|---|---|---|
| oracle (SC, true reference at c) | 0.879 | 0.054 | — | — |
| floor: v1.1 | 0.779 | 0.330 | 0.455 | — |
| B1: per-bin speed slopes | **0.473** | 0.328 | 0.459 | **FAIL** (all three) |
| B3: threshold only | 0.748 | 0.212 | 0.269 | **FAIL** (FA > 0.15, AUC −0.031) |

**Per set:**
- B3 removes the false alarms of PU, UOS a/b, SQV and Ottawa 2018 (FA → 0).
  It leaves DLR, UPM a/b and Saarland at FA 0.68–1.0, and costs AUC where the
  speed varies inside a fold (SQV 0.94 → 0.67, Ottawa 2018 0.89 → 0.71).
- B1 fixes PU (FA 1.0 → 0.01) and CWRU, but scrambles the ranking almost
  everywhere else.

**Diagnostic, not gated** (scratch run, same functions):
- B1 with slopes fitted on the **same** set works where the speed response
  is regular:
  - PU: CG AUC 0.24 → 0.88, FA 1.0 → 0.16;
  - DLR: FA 0.68 → 0.03;
  - SQV unchanged.
  - Optimistic and partly circular: PU and DLR have two speeds, so the fit
    is exact.
- **The fitted slope vectors of different sets are nearly uncorrelated.**
  Pairwise r is mostly between −0.15 and +0.25, and UOS-a vs SDUST is −0.76.

**Reading (§4 "neither").** At the resolution of 135 geometry-free bins, the
way a healthy spectrum moves with speed is **rig-specific**. Speed changes the
resonances excited and the transfer path, and these differ between rigs. An
average learned over other bearings is the wrong correction. Threshold-only
transfer (B3) helps but does not reach the gate.

**Consequences:**
1. **v1.1 stays** the detection baseline under a condition gap (FA 0.33),
   with B3 noted as a partial fix.
2. **A unit with healthy data at two speeds could estimate its own slopes**
   (the in-sample row). Whether that holds without circularity is a cheap
   follow-up: fit on R plus one more condition, test on the rest.
3. **For M1/M2.** A model that transfers must read the **target's own**
   reference, not apply a population average. That argues for M2
   (reference-conditioned) over a population speed-correction inside M1.
   B4, a small MLP from (μ_R, s0, s) to μ(s), meets its run condition (the
   gap to the oracle is > 0.05). It would be the first, smallest version of
   that idea and needs its own pre-registration.
