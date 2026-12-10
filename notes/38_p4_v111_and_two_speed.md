# 38. v1.1.1 (geometry-free bins that are never empty) and two-speed self-calibration

**Pre-registration, written 2026-11-12, before any code for either was run on data.**
Motivation: notes/37 §6–7.

## P1. v1.1.1
**The defect** (notes/37 §6). v1.1 reads each 0.1-order bin as the peak FFT line inside it.
- **At low speed** a 1 s window has 1 Hz lines, wider than 0.1 order below 600 rpm, so some
  bins hold no line and read 0.
- **At high speed**, orders above the 6 kHz Nyquist limit hold no line.
- **Effect:** an empty reference bin has sd ≈ 0, so any energy there at the test speed gives
  an enormous z.

**v1.1.1, label-free:**
1. **Reading** (`geofree.read_bins_interp`).
   - A bin with ≥ 1 line keeps v1.1's value: the peak divided by the 0.5–12 order sum.
   - A bin with no line, but inside the spectrum's order range, takes the spectrum
     linearly interpolated at its centre.
   - A bin above the highest order of the spectrum reads 0.
2. **Scoring.** A bin whose reference sd is below 1e-4 is left out of the max z (in the
   reference and at test).
3. **Unchanged:** windows, envelope, normalisation, conformal threshold (α = 0.10) and
   cross-fitting.

**Parity requirement.**
- For every window where every bin holds ≥ 1 line (all original sets except possibly the
  edges), v1.1.1's features equal v1.1's exactly.
- Checked as: the fraction of identical feature rows per original set is reported. It must
  be 1.0 for CWRU, PU, HUST and Ottawa 2018 at the window level.

**Evaluation.**
- SC and CG folds of notes/34 on 18 sets, unchanged.
- Reported against v1.1, and against "v1.1 + mask only" (notes/37's floor_mask).

**Adopt v1.1.1 as the method's geometry-free reading if all of:**
1. mean SC AUC ≥ v1.1's − 0.005, and no set's SC AUC lower by more than 0.02;
2. mean CG worst-unit FA lower than v1.1's;
3. mean CG AUC ≥ v1.1's − 0.02.

## P2. Two-speed self-calibration (no cross-bearing learning)
**Setting.** A target unit whose healthy reference covers **two** conditions: R (as notes/34)
and R2.
- R2 is the next-lowest nominal speed. Ties: the lowest load; Saarland: position A.
- SQV, MAFAULDA and Ottawa 2018: R2 = the middle speed tertile.
- Units with fewer than 3 conditions are skipped (nothing left to test).

**Reference.** First halves of the healthy records at R and R2.

**Method (P2-slope).**
1. From the reference only: a_b = (m_R2,b − m_R,b) / log(v_R2 / v_R), the unit's own per-bin
   slope of mean log bin against log speed. v is the median window speed of each condition.
2. Every window (reference and test) is detrended: L' = L − a·log(v_window / v_R).
3. v1.1 (`fit_baseline`, max z, conformal threshold) runs on the detrended reference. The
   test is scored detrended.

**Comparison (P2-pool).** The same two-condition reference, pooled, without detrending.

**Tests.** Negatives: second halves at every c ∉ {R, R2}. Positives: faults at those c.

**Both feature readings:** v1.1 and v1.1.1 (with its mask).

**Reported, with no adoption gate.** This is a protocol question: does recording a target's
healthy data at a second speed buy the transfer that learning across bearings could not?
- mean AUC, FA and worst-unit FA over the sets with ≥ 3 conditions;
- each against the single-speed CG of the same units on the same test conditions.

**Reading.**
- **If P2-slope cuts CG worst-unit FA below 0.15 at AUC ≥ CG v1.1 − 0.02:** recommend
  "healthy reference at ≥ 2 speeds" as a deployment requirement (MASTER_PLAN §0 candidate).
- **Otherwise:** speed transfer needs more than a log-linear trend per bin.

**Implementation notes, fixed before running** (`scripts/analysis/p4_v111.py`):
- **Flat speed pair.** If R and R2 differ in speed by less than 5%, no slope can be
  estimated (HUST: same nominal speed, different loads). Then a = 0, so P2-slope = P2-pool;
  the report lists these units.
- **Separate code.** v1.1.1 lives in `features/geofree2.py`, and its caches go in
  `outputs/p4/cache2/`. `geofree.py`, `v2_cache.py` and `p4_cache.py` are untouched, so
  the committed v1.1 caches keep their fingerprints.
- **Caps.** Each fold part is capped with its own rng(0), so all P2 variants see identical
  test windows.

## Result (2026-11-12; runs `*_p4v111` (caches + eval) and `*_p4v111e` (eval with the parity-key fix); `outputs/p4/v111/report.md`)
**Parity: PASS.**
- v1.1.1's windows are bit-identical to v1.1's on CWRU, PU, HUST and Ottawa 2018 (1.000), and
  on every new set without empty bins.
- They differ only on DLR, UPM a/b/c and Saarland's low-speed records, exactly where v1.1 read
  an empty bin as 0.
- The first eval run showed PU at 0.25. My parity join used (recording, window), but PU repeats
  recording ids across its four conditions. The key now includes unit and condition. The
  committed v1.1 PU cache equals a fresh v1.1 computation.

**P1: v1.1.1 is adopted** (all three criteria).

| 18 sets | SC AUC | CG AUC | CG FA / worst |
|---|---|---|---|
| v1.1 | 0.869 | 0.779 | 0.330 / 0.455 |
| v1.1 + mask only | 0.869 | 0.735 | 0.128 / 0.233 |
| **v1.1.1** | **0.869** | **0.777** | **0.128 / 0.236** |

- Interpolating instead of only masking keeps the real fault signal:
  - DLR CG AUC 0.95 (mask only 0.41);
  - UPM a/b 0.95 / 0.98, with FA 1.0 → 0;
  - Saarland 0.64, FA 0.79 → 0.03.
- SC is unchanged on every set (largest change −0.005, Saarland).

**P2: two-speed reference.** 17 sets, units with ≥ 3 conditions, tests at c ∉ {R, R2}.

| features | reference | AUC | FA | worst-unit FA |
|---|---|---|---|---|
| v1.1.1 | one speed (R) | 0.787 | 0.129 | 0.230 |
| v1.1.1 | **two speeds, pooled** | **0.838** | **0.022** | **0.039** |
| v1.1.1 | two speeds, per-unit slope | 0.816 | 0.211 | 0.264 |
| v1.1 | two speeds, pooled | 0.837 | 0.244 | 0.262 |

**Readings.**
1. **A healthy reference recorded at a second speed buys what cross-bearing learning could not**
   (notes/36–37). With v1.1.1 and a pooled two-speed reference:
   - CG worst-unit FA drops from 0.23 to 0.04;
   - AUC rises by 0.05;
   - PU goes from 0.26 to 0.85 AUC, FA 1.0 → 0.025;
   - SDUST worst FA goes 0.80 → 0;
   - UOS-b goes 0.74 → 0.85.
   - Correction, 2026-11-26. The registered recommendation applied to P2-slope. Its worst-unit FA was 0.264, above the 0.15 limit.
   - Pooling reduced worst-unit FA to 0.039. At the calibrated threshold, mean fault-window recall fell from 0.381 to 0.292 on the same test conditions. SDUST’s two reference conditions had the same median RPM. WP30 will test how much of the benefit comes from speed coverage at a fixed recording budget.
2. **Covering the range beats extrapolating a trend.**
   - The per-unit log-linear slope is worse than pooling: UOS worst FA 1.0, Ottawa 2018 0.29.
   - A two-point slope per bin is too noisy to extrapolate.
   - Interpolating between recorded speeds is the safe use of a multi-speed reference.
3. **What still fails.**
   - UOS-a: AUC 0.49 even with two speeds.
   - Saarland: worst FA 0.22, with only 1.1× between R and R2 (same speed, different load or
     position).
   - MAFAULDA and DIRG: AUC 0.63–0.69, short records.
