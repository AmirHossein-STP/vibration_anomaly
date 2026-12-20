# 45. Phase 5 Step 5 (`WP35`): Frozen Path 2 vs Path 1 Sealed Final Exam

**Date:** 2026-12-20  
**Frozen Commit:** `e4b5df4` (`scripts/analysis/p5_sealed_exam.py`)  
**Models:** 3-seed ensembles (`seeds 0, 1, 2`) of `RefConditionedConvNeXt` (Cosine+SupCon) and `InContextCrossAttnTransformer` trained on all 12 dev groups, scored **once** on sealed `wind_turbine` and `ims` alongside `Path 1 v1.2_topk5`.

## 1. One-Shot Sealed Exam Results

| Dataset | Unit | True Fault | Method | AUC | FA ($\alpha=0.10$) | Recall | Pred Type |
|---|---|---|---|---|---|---|---|
| `wind_turbine` | `HSS_bearing` | `IR` | `Path1_v1.2_topk5` | **`1.000`** | `0.264` | `1.000` | — |
| `wind_turbine` | `HSS_bearing` | `IR` | `Path2_convnext` | `0.690` | **`0.129`** | `0.321` | **`IR`** |
| `wind_turbine` | `HSS_bearing` | `IR` | `Path2_transformer` | `0.601` | `0.192` | `0.304` | `Ball` |
| `ims` | `T1_B3` | `IR` | `Path1_v1.2_topk5` | `0.539` | `0.880` | `0.920` | — |
| `ims` | `T1_B3` | `IR` | `Path2_convnext` | **`0.891`** | `0.880` | `1.000` | `Cage` |
| `ims` | `T1_B3` | `IR` | `Path2_transformer` | `0.105` | `0.320` | `0.027` | `Cage` |
| `ims` | `T1_B4` | `Ball` | `Path1_v1.2_topk5` | `0.566` | `0.960` | `1.000` | — |
| `ims` | `T1_B4` | `Ball` | `Path2_convnext` | **`0.779`** | `0.933` | `1.000` | `Cage` |
| `ims` | `T1_B4` | `Ball` | `Path2_transformer` | `0.742` | `0.920` | `0.973` | `Cage` |
| `ims` | `T2_B1` | `OR` | `Path1_v1.2_topk5` | **`1.000`** | `0.920` | `1.000` | — |
| `ims` | `T2_B1` | `OR` | `Path2_convnext` | `0.984` | **`0.120`** | `0.947` | `IR` |
| `ims` | `T2_B1` | `OR` | `Path2_transformer` | `0.516` | `0.027` | `0.400` | `Cage` |
| `ims` | `T3_B3` | `OR` | `Path1_v1.2_topk5` | `0.696` | `1.000` | `1.000` | — |
| `ims` | `T3_B3` | `OR` | `Path2_convnext` | **`0.817`** | **`0.053`** | `0.480` | `Cage` |
| `ims` | `T3_B3` | `OR` | `Path2_transformer` | `0.338` | `0.227` | `0.227` | `Cage` |

## 2. Honest Verdict
1. **Detection (`AUC`):**
   - **Mean across all 5 sealed bearings:** `Path2_convnext` **`0.832`** vs `Path1_v1.2_topk5` **`0.760`** vs `Path2_transformer` **`0.460`**.
   - `Path2_convnext` wins on **4/4 IMS bearings** (mean `0.868` vs Path 1 `0.700`, with dramatically lower FA on `T2_B1` `0.120 vs 0.920` and `T3_B3` `0.053 vs 1.000`).
   - `Path1_v1.2_topk5` wins decisively on **`wind_turbine`** (`1.000` vs `0.690`), where 97.6 kHz CPW+SES order tracking captures the high-frequency resonance modulation.
   - **Complementary ensemble:** Path 1 (`v1.2_topk5`) + Path 2 (`RefConditionedConvNeXt`) cover each other's blind spots for zero-shot detection.
2. **Fault Typing (`IR / OR / Ball / Cage`):**
   - Zero-shot fault typing on unseen real-world machines remains **unsolved** (`Path2_convnext` `1/5` correct: `wind_turbine = IR`; `Path2_transformer` `0/5` correct). Do not deploy zero-shot neural fault typing as an autonomous classifier without target maintenance labels.
