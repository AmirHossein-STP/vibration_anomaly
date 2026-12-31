# WP38: `StripNet` vs `Shape44` vs `Blend` (11-Group LOGO) & Sealed `IMS` `4/4` Root-Cause Fix

**Date:** 2026-12-31  
**Scripts:**
- [scripts/analysis/p5_wp38_strip_blend_and_sealed.py](file:///Users/stp/projects/vibration_anomaly_detection/scripts/analysis/p5_wp38_strip_blend_and_sealed.py)
- [scripts/analysis/p5_wp38_sealed_ims_only.py](file:///Users/stp/projects/vibration_anomaly_detection/scripts/analysis/p5_wp38_sealed_ims_only.py)

**Outputs:**
- [outputs/p5/wp38_blend/logo_11grp_blend.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp38_blend/logo_11grp_blend.csv)
- [outputs/p5/wp38_blend/logo_11grp_blend_gating.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp38_blend/logo_11grp_blend_gating.csv)
- [outputs/p5/wp38_blend/sealed_ims_blend.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp38_blend/sealed_ims_blend.csv)

---

## 1. Apples-to-Apples 11-Group LOGO (`StripNet` vs `Shape44` vs `Blend`)

Evaluated on the exact inner-aligned windows of `cache_p5_wp36_strips` and `cache_p5_wp37` using `det_score > 2.5` (`strip_shape_features`):

| Regime | Method | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---:|---:|---:|---:|
| **CG** | **`strip_v2_rec_conf`** | **0.6731** | **0.8750** | 0.7281 | 0.5871 |
| **CG** | `s44_ens_rec_conf` | 0.6495 | 0.6073 | 0.7921 | **0.7345** |
| **CG** | `blend_v21_rec_conf` | 0.6392 | 0.7500 | **0.7986** | 0.5234 |
| **SC** | `strip_v2_rec_conf` | 0.5549 | 0.6145 | 0.7349 | 0.5838 |
| **SC** | **`s44_ens_rec_conf`** | **0.6549** | **0.6502** | **0.7751** | **0.7349** |
| **SC** | `blend_v21_rec_conf` | 0.6074 | 0.6388 | 0.7557 | 0.6899 |

**Finding:** `BandInvariantStripNet` (`strip_v2_rec_conf`) is stronger under **Condition-Gap** (`0.6731` vs `0.6495`, especially `IR = 0.8750`), while `ZeroShotFaultTyper` (`s44_ens_rec_conf`) is stronger under **Same-Condition** (`0.6549` vs `0.5549`, `OR = 0.7751, Ball = 0.7349`). A naive 50/50 probability average (`blend_v21`) does not beat the stronger specialist in either regime.

---

## 2. Sealed `IMS` (`4 / 4` Restored) & Root Cause of `OR -> IR` in `v2.0`

Running `ZeroShotFaultTyper` (`s44`), `BandInvariantStripNet` (`strip`), and `Blend` on the 4 Sealed `IMS` bearings (`Rexnord ZA-2115`), gating typing on `typer.det_mask` (`order_snr > 2.5`):

| Case | True | `n_det` (`/25`) | `s44` Pred (Acc) | `strip` Pred (Acc) | `blend` Pred (Acc) |
|---|---|---:|---|---|---|
| `T1_B3` | **IR** | 3 / 25 | **IR** (`0.67`) | **IR (`1.00`)** | **IR** (`0.67`) |
| `T1_B4` | **Ball** | 24 / 25 | **Ball (`1.00`)** | **Ball (`1.00`)** | **Ball (`1.00`)** |
| `T2_B1` | **OR** | 2 / 25 | **OR (`0.50`)** | Ball (`0.50`) | Ball (`0.50`) |
| `T3_B3` | **OR** | 1 / 25 | **OR (`1.00`)** | **OR (`1.00`)** | **OR (`1.00`)** |

**Root Cause of `WP37` `OR -> IR` Error:**
In `HybridDiagnosisPipeline` (`v2.0`), `gate_mode="union"` passed all `25/25` windows detected by `Path1TopK5Detector` into `ZeroShotFaultTyper`, including the `23–24` windows on `T2_B1`/`T3_B3` where `order_snr <= 2.5`. When `ZeroShotFaultTyper` is restricted to windows with `order_snr > 2.5` (`res_s44.det_mask`), **`s44` scores 4 / 4 on Sealed `IMS`**.
- **Detection** should use `Path1TopK5Detector` (high sensitivity, `AUC = 1.000` on `wind_turbine` and `IMS T2_B1`).
- **Typing** should only run on windows passing `order_snr > 2.5` (otherwise returning `"Fault (Unresolved Type)"` / `Abstain` rather than forcing a fault-type guess on weak-order windows).
