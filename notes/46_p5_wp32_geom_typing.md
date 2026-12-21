# 46. Phase 5 (`WP32`): Geometry-Aligned Multi-Band + Transplant Zero-Shot Fault Typing

**Date:** 2026-12-21  
**Scripts:** `scripts/analysis/p5_geom_typing.py`, `scripts/analysis/p5_geom_typing_v2.py`, `scripts/analysis/p5_geom_ims_exam.py`

## 1. Motivation
Path 2 end-to-end STFT models (`RefConditionedConvNeXt`, `InContextCrossAttnTransformer`) failed zero-shot fault typing on unseen bearings with different fault-order ranges (e.g., `IMS Rexnord ZA-2115` has `BPFO=7.76, BPFI=11.24` vs CWRU `3.58, 5.42`). Explicitly aligning the multi-band envelope spectrum to `[BPFO×1..5, BPFI×1..5 ±1X, BSF×1..3, FTF×1..2]` (`X_geom`, 7 bands × 17 features → 86/120 rate-invariant z-score features) maps every bearing's fault orders to the exact same feature columns.

## 2. Strict LOGO Benchmark (6 Geometry-Known Groups, 5 Seeds)
Groups: `G01_cwru`, `G02_paderborn`, `G03_spectraquest` (`sqv_hr`, `mafaulda_hr`), `G05_mfpt`, `G10_dirg`, `G15_sdust`.
*(Note: Only `G03_spectraquest` has `Cage` among these 6 sets, so `rec_Cage = 0` when `G03` is held out.)*

| Regime | Method | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---|---|---|---|
| **SC** | `v1.1_physics` | `0.3682` | `0.1742` | `0.6205` | `0.1607` |
| **SC** | `geom_cos_mlp` (v1) | `0.5204` | `0.4547` | `0.6221` | `0.4438` |
| **SC** | `geom_mlp_dir_det` (v2, detected `max_z > 3`) | **`0.5794`** | `0.5194` | `0.7018` | `0.4349` |
| **CG** | `v1.1_physics` | `0.2633` | `0.1310` | `0.6143` | `0.1189` |
| **CG** | `geom_cos_mlp` (v1) | `0.4454` | `0.5219` | `0.4021` | `0.4177` |
| **CG** | `geom_ens_dir_det` (v2, detected `max_z > 3`) | **`0.4596`** | `0.5591` | `0.4387` | `0.3684` |

**Gate 4 Verdict (`>= +0.05` over `v1.1`):** **PASS** (`+0.152` to `+0.223` on SC; `+0.182` to `+0.190` on CG).

## 3. Sealed `IMS` (`Rexnord ZA-2115`) Zero-Shot Typing
| Unit | True | `v1.1` Pred (`win_acc`) | `geom_ens` Pred (`win_acc`) | `geom_ens` Class Probs `[IR, OR, Ball, Cage]` |
|---|---|---|---|---|
| `T1_B3` | `IR` | `IR` (`0.333`) | `Ball` (`0.333`) | `[0.316, 0.195, 0.343, 0.146]` |
| `T1_B4` | `Ball` | `IR` (`0.133`) | `IR` (`0.200`) | `[0.377, 0.180, 0.242, 0.202]` |
| `T2_B1` | `OR` | `IR` (`0.367`) | **`OR` (`0.833`)** | `[0.147, 0.691, 0.090, 0.072]` |
| `T3_B3` | `OR` | `IR` (`0.367`) | `IR` (`0.333`) | `[0.421, 0.365, 0.133, 0.081]` |

Mean window typing accuracy on IMS: **`0.425`** (`geom_ens`) vs **`0.300`** (`v1.1_physics`) and `0.000` (Path 2 STFT).
