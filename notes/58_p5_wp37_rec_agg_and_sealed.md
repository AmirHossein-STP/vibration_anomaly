# WP37: Unified 11-Group Benchmark, Filtered Recording Aggregation, and Sealed Exam (`v2.0`)

**Date:** 2026-12-31  
**Scripts:**
- [scripts/analysis/p5_wp37_unified.py](file:///Users/stp/projects/vibration_anomaly_detection/scripts/analysis/p5_wp37_unified.py)
- [scripts/analysis/p5_wp37_best_blend.py](file:///Users/stp/projects/vibration_anomaly_detection/scripts/analysis/p5_wp37_best_blend.py)
- [scripts/analysis/p5_wp37_sealed_exam.py](file:///Users/stp/projects/vibration_anomaly_detection/scripts/analysis/p5_wp37_sealed_exam.py)

**Outputs:**
- [outputs/p5/wp37_unified/logo_11grp_shape54.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp37_unified/logo_11grp_shape54.csv)
- [outputs/p5/wp37_unified/logo_11grp_shape44_rec.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp37_unified/logo_11grp_shape44_rec.csv)
- [outputs/p5/wp37_unified/logo_11grp_shape44_rec_gating.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp37_unified/logo_11grp_shape44_rec_gating.csv)
- [outputs/p5/wp37_unified/sealed_exam_v2.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp37_unified/sealed_exam_v2.csv)

---

## 1. Unified 11-Group Cache (`WP37_CACHE`)

Built `/home/homa/work/cache_p5_wp37` on the RTX 3090 server (`185.13.231.186`), covering all 11 machine groups:
`cwru`, `dirg_hr_full`, `sdust_hr_full`, `mafaulda_hr`, `saarland_hr_full`, `nln_emp`, `jnu_hr`, `upm_ac_hr`, `paderborn`, `mfpt`, `xjtu_sy`.

---

## 2. `shape_54` Ablation vs `shape_44` (11-Group LOGO)

Adding 10 extra ratio/difference features (`shape_54`) degraded single-window `ens50_det` accuracy compared to `shape_44`:

| Regime | Feature Set | `ens50_det` bAcc | `cos_mlp_det` bAcc | `wp32c_det` bAcc |
|---|---|---:|---:|---:|
| **CG** | `shape_54` | 0.6295 | 0.6266 | 0.6430 |
| **CG** | `shape_44` | **0.6488** | **0.6439** | 0.6400 |
| **SC** | `shape_54` | 0.6878 | 0.6876 | 0.6757 |
| **SC** | `shape_44` | **0.6944** | **0.6895** | 0.6671 |

`shape_44` remains the cleaner, better-generalizing feature set.

---

## 3. Filtered Confident Recording Aggregation (`shape_44`)

Instead of averaging probabilities across all windows in a recording (`_win`) or all detected windows (`_rec_det`), **`_rec_conf`** aggregates only detected windows whose margin passes `margin >= 0.15` (falling back to `_rec_det` if no window passes):

| Regime | Method | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---:|---:|---:|---:|
| **CG** | `ens50_win` | 0.6399 | 0.6571 | 0.8015 | 0.6256 |
| **CG** | `ens50_det` | 0.6488 | 0.6962 | 0.7961 | 0.6337 |
| **CG** | `ens50_rec_det` | 0.6697 | 0.6858 | 0.7983 | 0.7429 |
| **CG** | **`ens50_rec_conf`** | **0.6850** | 0.7045 | 0.8065 | **0.7652** |
| **SC** | `ens50_win` | 0.6577 | 0.6675 | 0.7990 | 0.7142 |
| **SC** | `ens50_det` | 0.6944 | 0.7338 | 0.8306 | 0.7421 |
| **SC** | `ens50_rec_det` | 0.6904 | 0.7337 | 0.8427 | 0.7126 |
| **SC** | **`ens50_rec_conf`** | **0.7058** | 0.7300 | 0.8492 | **0.7699** |

**Margin Gating (`ens50_det`, single-window):**
- **CG:** `thr=0.15` -> `cov=0.9249, bacc=0.6594`; `thr=0.30` -> `cov=0.8118, bacc=0.6831`; `thr=0.45` -> `cov=0.6339, bacc=0.7068`.
- **SC:** `thr=0.15` -> `cov=0.9071, bacc=0.7118`; `thr=0.30` -> `cov=0.7932, bacc=0.7125`; `thr=0.45` -> `cov=0.6267, bacc=0.7335`.

---

## 4. Sealed Exam (`HybridDiagnosisPipeline` v2.0, Zero Target Fault Leakage)

Evaluated `HybridDiagnosisPipeline` (`Path1TopK5Detector` + `ZeroShotFaultTyper` trained on 5,189 windows across 10 groups, with automatic `geom=None` fallback) on the two sealed datasets:

| Dataset | Case | True | Mode | AUC | Pred | Confident Win Acc (`n_conf`/25) |
|---|---|---|---|---:|---|---:|
| `wind_turbine` | `HSS_bearing` (`97.6 kHz`) | `IR` | `geometry_free_fallback` | **1.0000** | `Fault (Unknown Geometry)` | `Recall=1.0000` (note: `FA=1.000` at fixed `det_z_thr=2.5`) |
| `ims` | `T1_B4` (`Rexnord ZA-2115`) | `Ball` | `hybrid_typed` | **0.9616** | **`Ball`** | **1.0000** (`25/25`) |
| `ims` | `T1_B3` (`Rexnord ZA-2115`) | `IR` | `hybrid_typed` | 0.3504 | **`IR`** | 0.4286 (`14/25`) |
| `ims` | `T2_B1` (`Rexnord ZA-2115`) | `OR` | `hybrid_typed` | **1.0000** | `IR` | 0.0476 (`21/25`) |
| `ims` | `T3_B3` (`Rexnord ZA-2115`) | `OR` | `hybrid_typed` | 0.6688 | `IR` | 0.1053 (`19/25`) |

**Key Takeaways from Sealed Exam:**
1. **`wind_turbine` (`97.6 kHz`, `geom=None`):** Geometry-free fallback achieved **AUC = 1.0000**, though the fixed `det_z_thr=2.5` triggered on the healthy test split (`FA=1.000`), indicating threshold calibration should be percentile-based on target healthy support rather than a fixed `z=2.5`.
2. **`ims` typing:** `T1_B4` (`Ball`, `1.000` conf_win_acc, `AUC=0.9616`) and `T1_B3` (`IR`, summary `IR`) were typed correctly, while both `OR` bearings (`T2_B1`, `T3_B3`) were misclassified as `IR` despite strong detection (`25/25` detected, `AUC=1.0000` on `T2_B1`). This `OR -> IR` confusion on unseen real-run-to-failure bearings is the key remaining error mode for `ZeroShotFaultTyper` (`shape_44`).
