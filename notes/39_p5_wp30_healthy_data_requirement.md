# 39. WP30: how much healthy data, at how many speeds, does detection need?

**Pre-registration, written 2026-11-12, before any WP30 code was run on data.**

**The owner's question.** "Healthy data at two or three speeds is an assumption; we must
know." notes/38 P2 showed that a pooled two-speed reference gives CG worst-unit FA 0.04
(one speed: 0.23). WP30 measures this systematically, so the deployment requirement rests on
evidence.

## 1. Units, speed levels, designs
**Features and scorer.**
- Features: v1.1.1 (`features/geofree2`, the `outputs/p4/cache2` caches).
- Scorer: v1.1.1 (max z over bins not empty in the reference, cross-fitted conformal threshold
  at α = 0.10), i.e. `p4_v111.make_scorer(…, mask=True)`.
- Windows: the halves of notes/34 §2 (reference from first halves, negatives from second
  halves). Caps: 3000 per part, each with its own rng(0).

**Speed of a condition.** The median window rpm of its healthy windows.
- **Speed levels** of a unit: its conditions grouped by speed, where speeds within 2% of each
  other form one level.
- A level's speed is the median of its conditions' speeds.
- **Eligible units:** ≥ 3 speed levels, each with ≥ 9 first-half healthy windows at its base
  condition.
- **Base condition of a level:** `p4_baselines.reference_condition` (the notes/34 R rule) applied
  to that level's conditions. For L1 this is exactly R.
- **Eligible sets:** JNU, PLA, DIRG, SQV, UPM a/b, UOS a/b/c, MAFAULDA, SDUST, Saarland, CWRU,
  Ottawa 2018.
- **Ineligible** (fewer than 3 levels): DLR, PU, HUST, UPM c.

**Designs.** L1 < … < Lk are the unit's levels; mid = L[k//2].

| design | reference levels |
|---|---|
| D1-low / D1-mid / D1-high | {L1} / {mid} / {Lk} |
| D2-adj | {L1, L2} |
| D2-span | {L1, Lk} |
| D3 | {L1, mid, Lk} |

- **Reference:** the first halves of the healthy records at the **base condition** of each
  reference level.
- **Tests:** every condition not used as a reference.
  - negatives: second halves of its healthy records;
  - positives: its fault records (all fault types).

**Scorers:**
- **pooled:** one baseline over all reference windows.
- **speed-local:** for a test condition, the baseline over the reference windows of the
  2 reference levels nearest in |log speed|. For one-level designs it is identical to pooled.

## 2. Outputs
1. **Per design × scorer:** mean over sets of AUC, FA and worst-unit FA (the max over a unit's
   test conditions, then the mean over units).
2. **Coverage curve.** Every (design, unit, test condition) carries:
   - d = min over reference levels of |log(v_test / v_ref)|;
   - inside = whether v_test lies within [min ref, max ref].

   Then mean AUC, mean FA and the 90th-percentile FA per d bin:
   [0, 0.05), [0.05, 0.1), [0.1, 0.2), [0.2, 0.4), [0.4, 0.7), [0.7, ∞), separately for inside
   and outside. Units are weighted equally.
3. **Budget curve.** D1-low and D2-span (pooled) with 25 / 50 / 100% of each reference
   record's first-half windows, keeping the earliest ones (as if recording stopped earlier).
4. **Abstain rule.** r* = the largest ratio in {1.05, 1.1, 1.2, 1.3, 1.5, 2, 3} such that, over
   the pooled scorer's **outside** test conditions with d ≤ log r, the mean over sets of
   worst-unit FA is ≤ 0.10.
   - Deployment: a test speed outside the reference range by more than ×r* is reported as
     "uncovered speed", not scored.
   - Reported: the fraction of each set's test conditions that would be abstained, under
     D1-low, D2-span and D3.

## 3. Parity (before any number is read)
On (unit, test condition) pairs present in both, **D1-low pooled must equal notes/38 P2
"single"** (`outputs/p4/v111/p2.csv`, v1.1.1 features). Same reference, same caps, same
scorer, so it must match exactly.

## 4. Readings
**No gate**: WP30 is a measurement. The deliverable is a deployment rule.
- How many speeds: the smallest design with mean worst-unit FA ≤ 0.10 and AUC within 0.02 of
  the best design.
- What spacing: span vs adjacent.
- Pooled or speed-local.
- How many minutes: the smallest budget within 0.02 AUC and 0.02 FA of 100%.
- r*.

**If no design reaches worst-unit FA ≤ 0.10:** detection under speed change needs a reference
at (or within ×r of) the operating speed. The rule becomes "record healthy data at every
speed you will monitor".
