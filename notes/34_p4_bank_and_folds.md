# 34. Phase 4 data bank v2: what was fetched, and the fold rules for the new sets

**Written 2026-11-12, after the WP20 fetch and before any scoring code read the new
sets' labels** (notes/33 §3). Everything below comes from the publishers'
documentation and file names (probe outputs in `outputs/p4/probe/`); no signal
statistic was looked at except the speed-pulse check of SQV.

## 1. What is on the vault (format `p4bank-1`)
`remote/datasets/bank.py` writes every new set the same way:
- 12 kHz, the rate every analysis here uses;
- int16 with a per-channel scale;
- `records.csv` with unit, bearing, condition, label and other metadata;
- revolution times where a tachometer or keyphasor exists.

Raw archives were checked against the publisher checksums. Their sha256 is in
`remote/datasets/manifests/`, and they were then deleted. Every downloaded data
file maps to exactly one record (checked 2026-11-12).

| set | records | h | unit | conditions | labels | kept channels |
|---|---|---|---|---|---|---|
| jnu | 12 | 0.05 | rig | 600/800/1000 rpm | 0,1,2,3 | vertical |
| dlr | 28 | 0.23 | rig | 60/500 rpm x 5/8.8 kN | 0,1,2 | radial |
| pla | 64 | 0.53 | rig | 1200/1800/2400 rpm + 200-2400-200 sweep | 0-5; gear faults as other_fault | CH1-3 (undocumented) |
| dirg | 119 | 0.33 | rig (B1) | 100-500 Hz x 0/1000/1400/1800 N | 0,1,3 | A1 radial y, z |
| sqv | 51 | 0.31 | rig | run-up/hold/run-down, measured speed | 0,1,2 | vib + revs |
| upm_a/b/c | 45/45/15 | 1.2 | rig | 200/350/500 rpm (c: 500) | 0,3 / 0,7 / 0-3 | Rod_1 |
| uos_a/b/c | 192 x 3 | 12.8 | rig per bearing type | 600-1600 rpm (6) | 0-3; rotor faults as other_fault | vib |
| mafaulda | 1120 | 1.6 | rig | ~49 speeds 737-3686 rpm | 0,2,3,4; imbalance mass as other_fault | both radial + revs |
| sdust | 381 | 4.3 | rig | 6 speeds + 3 random-speed ranges x 4 loads | 0-3 | zcjxia +Z, +Y |
| saarland | 1151 | 9.6 | bearing (B10/B20/B30) | 4 speeds x 4 forces x 4 positions | 0,1 | ai0, ai2; first 30 s |

**Not in the bank:**
- unsw: no healthy state, and parquet needs pyarrow;
- hust_hz: Google Drive / Quark only;
- nln_emp: the 4TU API returned nothing.

**Known limitations:**
- Everything above 6 kHz is gone.
- Saarland keeps 30 of its 60 s.
- For PLA and SDUST the documentation does not say which axis is radial.
- MAFAULDA and DIRG: one bearing per fault class, so fault class and bearing are
  the same thing (notes/32).

## 2. Fold rules for the new sets (WP21 and after)
**Unit.**
- **saarland:** the bearing. Each bearing is measured healthy, then damaged.
- **Every other new set:** the rig in one mounting (machine baseline), with the
  rig's healthy bearing as the reference. UOS has one unit per bearing type.
  MAFAULDA uses one unit with channel 0 (underhang radial).

**Records left out.**
- other_fault ≠ "": gear, rotor or added-mass faults, on both sides.
- Varying-speed records **without** measured speed: the SDUST random-speed files
  and the PLA sweep. They join once a speed estimate exists. That estimate is a
  separate step and will be pre-registered before use.

**Condition.**
- The documented nominal speed and load, plus position for Saarland.
- SQV: the window's measured speed, in tertiles of the unit's healthy speed range.

**Window split of healthy records.** Within each healthy record, windows with
`t0 + 1 s <= mid` are reference candidates and windows with `t0 >= mid` are
held-out negatives, where mid is the record's midpoint. This mirrors Ottawa
2023's own-baseline rule. Every record keeps both halves, so a condition's
reference and its test negatives never share a window.

**SC fold (per condition c):**
- reference: first halves of the healthy records at c;
- negatives: second halves at c;
- positives: fault records at c.

**CG fold (per unit):**
- R = the lowest nominal speed (ties: lowest load; Saarland: also position A).
  For SQV, R is the lowest speed tertile.
- reference: first halves of the healthy records in R;
- tested at every c ≠ R: negatives = second halves at c; positives = faults at c.

**SC − CG gap.** It is computed over the same c ≠ R, so only the reference
changes.

**Metrics.**
- Per (unit, c), as in notes/33 §4: AUC, FA at the conformal threshold
  (α = 0.10), and recall.
- Averaged over c, then over units, then over sets.
- Race faults (1, 2, 5, 6, 7) and ball/cage (3, 4) are reported separately.
- Cap: 3000 windows per fold part, with seed 0.

**Typing (physics).** Only where the geometry is documented: dirg, sdust (6205
from the PDF), mafaulda, sqv (6203), uos_a (6204), upm (22205E1KC3) and saarland
(NU206). Each needs a catalogue entry with its source first (bearings.py,
tests/test_bearings.py).

## 3. Amendment, 2026-11-12, before any DIRG or MAFAULDA score was seen
The first WP21 run skipped every DIRG and MAFAULDA fold. In the code, a
reference needed at least 20 windows. That number was never fixed here, and it
cannot be met by records of 10 s (DIRG) or 5 s (MAFAULDA). Every other set was
unaffected (0 skipped folds). Changes:
- **A1:** minimum reference = 9 windows, the smallest n for which the
  conformal threshold at α = 0.10 exists (`method.conformal_threshold`).
- **A2:** MAFAULDA conditions are measured-speed tertiles of the unit's
  healthy range, as for SQV. Its ~49 speeds each have one 5 s record, so a
  per-speed reference would hold 4 windows. R = the lowest tertile.

## 4. CG folds for the original sets (written 2026-11-12, before scoring them in CG)
**Rules.** Same harness as §2: halves of each healthy record, per-condition SC,
and CG from the reference set R. Data are the committed geometry-free caches
(`v2_cache.load_v2(fset="geofree")`). The Phase 3 A0 SC folds stay the reference
numbers for these sets. This section only adds CG and its matched SC.

| set | unit | condition | R | positives |
|---|---|---|---|---|
| cwru | the rig (one healthy record per load) | motor speed 1797 / 1772 / 1750 / 1730 rpm (load 0–3 HP) | 1730 rpm (lowest speed) | all DE faults |
| pu | the rig (healthy K001–K006 pooled) | N09_M07_F10, N15_M01_F10, N15_M07_F04, N15_M07_F10 | N09_M07_F10 (900 rpm) | all faults; artificial and real also reported apart |
| hust | bearing type 6204–6208 | load 0 / 200 / 400 W | 0 W (same nominal speed; lowest load) | all faults of that type |
| ottawa_2018 | the rig | measured-speed tertiles (as SQV) | lowest tertile | all faults |

MFPT, Ottawa 2023 and the run-to-failure sets have a single condition, so
they get SC only. Their SC numbers are Phase 3's.
