# WP40: Full 13-Dataset Unified Benchmark (`15,831` Windows), Updated `v2.1` Checkpoint, & Sealed Exam

**Date:** 2026-12-31  
**Scripts:**
- [scripts/analysis/p5_wp40_build_all.py](file:///Users/stp/projects/vibration_anomaly_detection/scripts/analysis/p5_wp40_build_all.py)
- [scripts/analysis/p5_wp40_logo_and_sealed.py](file:///Users/stp/projects/vibration_anomaly_detection/scripts/analysis/p5_wp40_logo_and_sealed.py)

**Outputs & Checkpoint:**
- [outputs/p5/wp40_all13/logo_13ds_shape44_rec.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp40_all13/logo_13ds_shape44_rec.csv)
- [outputs/p5/wp40_all13/logo_13ds_shape44_rec_gating.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp40_all13/logo_13ds_shape44_rec_gating.csv)
- [outputs/p5/wp40_all13/sealed_exam_wp40.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp40_all13/sealed_exam_wp40.csv)
- [outputs/checkpoints/hybrid_v21_typer.pt](file:///Users/stp/projects/vibration_anomaly_detection/outputs/checkpoints/hybrid_v21_typer.pt) (`1411.7 KB`, trained on `5,509` fault windows across all 13 datasets)

---

## 1. Dataset Audit & `WP40_CACHE` (`13` Verified Datasets, `15,831` Windows)
Added `sqv_hr` (`204` windows, `NSK 6203ZZ`) and `paderborn_ldm` (`480` windows, `61806-2RS`, 2ch RTF) to the 11 `WP37` datasets (`cwru`, `dirg_hr_full`, `jnu_hr`, `mafaulda_hr`, `mfpt`, `nln_emp`, `paderborn`, `saarland_hr_full`, `sdust_hr_full`, `upm_ac_hr`, `xjtu_sy`).

Excluded after physical/access audit: `arkansas` (`25–75 RPM` rotary simulator, no bearing geometry), `unsw` (no healthy `label=0`), `femto` (unlabeled failure modes), `seu` (`5120 Hz` Nyquist + unverified `3.33×` orders), and partial Mendeley datasets (`hust`, `ottawa_2018`, `ottawa_2023`, `HTTP 403` Cloudflare-gated).

---

## 2. 13-Dataset LOGO Results (`shape_44` + Filtered Confident Recording Aggregation)

| Regime | Method | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---:|---:|---:|---:|
| **CG** (9 groups) | `ens50_win` | 0.6648 | 0.6951 | 0.7922 | 0.6184 |
| **CG** (9 groups) | `ens50_det` | 0.7060 | 0.7505 | 0.7884 | 0.7009 |
| **CG** (9 groups) | `ens50_rec_det` | 0.7319 | 0.7577 | 0.8042 | 0.7872 |
| **CG** (9 groups) | **`ens50_rec_conf`** | **0.7379** | **0.7587** | **0.8143** | **0.7938** |
| **CG** (`margin >= 0.45`, `68.2%` cov) | **`ens50_det`** | **0.7681** | **0.8094** | **0.8733** | **0.7601** |
| **SC** (11 groups) | `ens50_win` | 0.6833 | 0.6821 | 0.7863 | 0.7049 |
| **SC** (11 groups) | `ens50_det` | 0.7173 | 0.7541 | 0.8220 | 0.7382 |
| **SC** (11 groups) | `ens50_rec_det` | 0.7214 | 0.7821 | 0.8446 | 0.7074 |
| **SC** (11 groups) | **`ens50_rec_conf`** | **0.7337** | **0.7944** | **0.8581** | **0.7385** |
| **SC** (`margin >= 0.45`, `62.6%` cov) | **`ens50_det`** | **0.7579** | **0.8583** | **0.9141** | **0.7443** |

---

## 3. Sealed Exam (`v2.1` Retrained on All 13 Datasets)

| Dataset | Case | True | Mode | AUC | Pred | Confident Win Acc (`n_conf`/25) |
|---|---|---|---|---:|---|---:|
| `wind_turbine` | `HSS_bearing` | `IR` | `geometry_free_fallback` | 0.9173 | `Fault (Unknown Geometry)` | `Recall=0.880`, `FA=0.267` |
| `ims` | `T1_B3` | `IR` | `hybrid_typed` | 0.3648 | **`IR`** | **1.000** (`2/25`) |
| `ims` | `T1_B4` | `Ball` | `hybrid_typed` | 0.9376 | **`Ball`** | **1.000** (`23/25`) |
| `ims` | `T2_B1` | `OR` | `hybrid_typed` | **1.0000** | **`OR`** | 0.500 (`2/25`) |
| `ims` | `T3_B3` | `OR` | `hybrid_typed` | 0.6896 | `Abstain` | `0/25` (`0` wrong types) |
