# 33. Phase 4 protocol: leave-one-lab-out with a healthy-only target and a condition gap

**Pre-registration.** Written 2026-10-29, before any Phase 4 dataset was downloaded, any cache was
built or any model was trained. The evidence behind it is in notes/32. Each model's own settings
(architecture, steps, augmentation strengths) get a short pre-registration note before its first
full run. This note fixes everything those runs share.

## 1. What is being tested
**The question.** Does a model that learns from many labelled source bearings beat method v1.1 on
a bearing it has never seen, given only that bearing's healthy data, and only at some of its
operating conditions?

Two tasks are scored:
- **Detection.** Faulty or not, with a threshold set from target healthy data only. The threshold
  must hold at conditions the healthy data did not cover.
- **Typing.** Inner race (1), outer race (2), ball (3) or cage (4), on detected faulty windows.
  Combined faults (5–7) count as positives for detection and are excluded from typing accuracy.

## 2. Data bank and groups
**Bank.** The Tier 0 + Tier 1 datasets of notes/32 §4. Tier 2 sets join the bank only if they are
in the cache before the first model run. Their group is assigned by the rule below and recorded
in the cache manifest.

**Never in training or model selection:**
- the sealed exam: `ferrara`, `kaist_rtf`, every other KAIST-group and Ferrara-lab set;
- the field-realism sets: SCA, the wind-turbine HSS bearing.

**Groups for leave-one-group-out.** A group is a lab, or a rig family shared across labs. Holding
out a group removes every one of its datasets from training.

| group | datasets |
|---|---|
| G01 cwru | cwru |
| G02 paderborn | pu, paderborn_ldm |
| G03 spectraquest | ottawa_2018, hust_hz, mafaulda, sqv (ER-16K / SpectraQuest rigs) |
| G04 ottawa23 | ottawa_2023 |
| G05 mfpt | mfpt |
| G06 hust_hanoi | hust |
| G07 xjtu | xjtu_sy |
| G08 ims | ims |
| G09 femto | femto |
| G10–G19 | dirg, unsw, saarland, uos (×3 together), dlr, sdust, jnu, nln_emp, upm (×3 together), pla |

Rules for groups:
- A Tier 2 set joins an existing group if it shares the lab or the rig model. Otherwise it gets a
  new group.
- Duplicates found by the hash check (e.g. CWRU copies inside SEU) are removed from the later
  set before grouping.

## 3. Units, references and folds
**Unit.** The thing whose own healthy data is the reference.
- Where each physical bearing is recorded healthy and then faulty (run-to-failure sets, Ottawa
  2023), the unit is the bearing.
- Where healthy and faulty are different physical bearings on one rig (CWRU, PU, Ottawa 2018,
  most Tier 1 sets), the unit is the **rig in one mounting**:
  - its healthy bearing(s) form the reference;
  - fault recordings are the positives.

  This is the "machine baseline" of notes/17, the only option those sets allow.
- The existing 9 datasets keep their committed fold rules (`p3_episodes.py`, notes/29 §2). New sets
  get rules of the same kind, written in their dataset card **from documentation only, before
  their labels are read by any scoring code**.

**Condition.** The documented operating point: nominal speed and load, plus mounting position
where it varies (Saarland). Time-varying recordings are binned by measured shaft speed into
tertiles of that unit's healthy speed range.

**Two folds per held-out unit:**
- **same-condition (SC):** reference and test share conditions. This is the v1.1 setting.
- **condition-gap (CG):** the reference is the unit's healthy windows at its **reference condition
  set R** only. R is the lowest nominal speed (ties: lowest load), or the lowest speed tertile.
  Test windows come from **every other condition**. Units with a single condition have SC only.

**Reference handling.**
- Reference windows are cross-fitted by recording group (`method.default_groups`), exactly as v1.1
  does.
- The threshold is the conformal quantile at α = 0.10 (`method.conformal_threshold`) of each
  model's own scores on the cross-fitted reference windows.

**Sampling.** At most 3000 windows per fold part (fixed seed 0), as in notes/29. The reference
method and every model see **identical windows**.

## 4. Metrics
Per held-out group, the mean over its units:

| task | metrics |
|---|---|
| Detection | window AUC; pAUC at FPR ≤ 0.1 (standardised, McClish); FA at the conformal threshold, mean and **worst unit**; recall at the threshold; recording verdicts at the bearing-service levels (watch 40%, faulty 50%; notes/14) |
| Typing | balanced accuracy over the classes present in the group; per-class recall (ball and cage always reported separately); rate of "unknown" |

**Aggregates:**
- unweighted mean over the held-out groups;
- the same over the **real-damage subset** (G02 real-damage codes, G07, G08, G09, G11 unsw,
  G17 nln_emp), reported separately;
- the **effective number of bearings** behind every number.

**Runs:** 5 seeds (0–4); mean ± sd. Last-epoch weights, no early stopping, nothing selected on a
held-out group.

**Model selection** (augmentation strength, steps) may use only the training groups, by an inner
leave-one-group-out over them. That costs compute, so each model's note may instead fix the
values in advance, as notes/29 did.

## 5. Reference method and parity
- **Reference:** method v1.1, scored by the same harness. Detection is the geometry-free max-z;
  typing is physics typing (which race's peaks rose most).
- **Parity gate, before any model trains.** The harness must reproduce
  `outputs/p3/a0_reference.json` for the 9 existing datasets (SC folds), exactly as Phase 3 A0 did.

## 6. Gate: when a model becomes the v2.0 candidate
On 5-seed means over the held-out groups, using the **CG folds** where they exist (SC otherwise),
**all** of:
1. detection: mean ΔAUC vs v1.1 ≥ **+0.03**;
2. no held-out group with ΔAUC < **−0.02**;
3. mean worst-unit FA ≤ v1.1's + **0.02**;
4. typing balanced accuracy ≥ physics typing + **0.05**;
5. the real-damage subset alone has mean ΔAUC ≥ 0.

**Reported, not gated:**
- the SC − CG AUC gap (condition invariance; a gap > 0.05 is called a failure of invariance);
- pAUC;
- recording verdicts.

## 7. Readings

| outcome | meaning |
|---|---|
| M1 passes | Learning across many bearings on physics-aligned input beats the hand score. The simplest passing model is frozen as v2.0, then the WP26 exam |
| M1 fails, M2 passes | Comparing against the unit's own healthy reference *has to be learned*, and an embedding plus kNN is not enough. M2 is frozen |
| both fail on typing only | Learning detects better but does not type better; v1.1's physics typing stays, with a learned detector if gates 1–3 and 5 hold |
| both fail, with the gain growing with the number of source groups (sources 1…N curve) | Data-limited: WP24 pretraining is justified; otherwise not |
| both fail | With today's public data, the learned models do not beat physics-aligned max-z against the unit's own baseline. **v1.1 stays.** The bank, the protocol and the baselines (WP21) are the result |
| the WP21 small model on the aligned view is within 0.01 AUC of M1 | Ship the small model (simpler is kept, MASTER_PLAN §7) |

## 8. The final exam
- After a model is frozen (fingerprints of code, cache and weights), the field-realism sets are
  scored once and reported.
- Then the sealed sets are scored, unsealed with `fetch.py unseal --confirm P4-EXAM`. Their
  protocol (units, reference period, readings) is written from the published articles before
  unsealing, as notes/28 §2 requires.
- If nothing is frozen, the exam is not spent.
