# Note 52 — WP32 v13: 9th LOGO Group (`G18_upm`, `FAG 22205E1KC3`) & 3-Class vs 4-Class (`Cage`) Ablation

**Date:** 2026-12-23  
**Script:** `scripts/analysis/p5_geom_9grp_4cls.py` (run `20261223-101419_p5_geom_9grp_4cls_v2`)  
**Catalog update:** `src/domain_adaptation/bearings.py` (`FAG 22205E1KC3`, `Z=15, d=7.0, D=38.5`; verified on `upm_c_hr` `OR_F4` `BPFO=6.14` and `IR_F4` `BPFI=8.86`)  
**Outputs:** `outputs/p5/wp32_geom_snr/logo_9grp_4cls.csv`, `logo_9grp_4cls_gating.csv`

---

## 1. 9-Group LOGO Summary (`top2_bctr`, `*_det`)

Added `upm_ac_hr` (`upm_a_hr` + `upm_c_hr`, `900` 2s windows: `Ball=600, Healthy=180, OR=60, IR=60`) as the 9th geometry-known LOGO group (`G18_upm`).

| Regime | Variant | `phys_det` | `cos_mlp_det` | `wp32c_det` | `hybrid_det` | `rec_IR` | `rec_OR` | `rec_Ball` | `rec_Cage` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SC** (9 groups) | **`3cls_top2_bctr`** | 0.6437 | **0.7011** | **0.7018** | 0.6776 | 0.7963 | 0.7441 | 0.5885 | 0.00 |
| **SC** (9 groups) | `4cls_top2_bctr` | 0.6437 | 0.6565 | 0.6876 | 0.6560 | 0.8006 | 0.6885 | 0.5661 | 0.25 |
| **CG** (8 groups) | **`3cls_top2_bctr`** | 0.4707 | **0.5730** | **0.5811** | 0.5029 | 0.6277 | 0.5738 | 0.5843 | 0.00 |
| **CG** (8 groups) | `4cls_top2_bctr` | 0.4707 | 0.5063 | 0.5366 | 0.4877 | 0.6204 | 0.4759 | 0.5562 | 0.00 |

## 2. Key Findings
- **Unseen `G18_upm` (`FAG 22205E1KC3`):** On **SC**, `wp32c_det` reaches **`0.9104`** and `cos_mlp_det` reaches **`0.8891`**, confirming zero-shot transfer to a double-row spherical roller bearing. (In CG, `G18_upm` only has `upm_a_hr` `Ball` at 350/500 rpm vs 200 rpm ref, where `0.3333` reflects single-class sensitivity at `500 rpm`.)
- **3-Class vs 4-Class (`Cage`):** Adding a 4th `Cage` head/prototype (`4cls_top2_bctr`) recovers `0.25` Cage recall on SC, **but** low-frequency shaft/sub-harmonic leakage into `FTF (0.4x)` causes false `Cage` predictions on `OR`/`Ball` windows (e.g. `G05_mfpt` SC `0.970 → 0.788`), hurting overall `fault_bacc` (`SC: 0.7018 → 0.6876`, `CG: 0.5811 → 0.5366`). **`3cls_top2_bctr` remains the preferred core classifier.**
- **Confidence Gating (`margin >= 0.45`):** Reaches **`0.7513`** on SC (`hybrid`, `66.4%` coverage) and **`0.6544`** on CG (`cos_mlp`, `51.0%` coverage).
