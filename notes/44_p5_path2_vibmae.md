# 44. Phase 5 Path 2: Step 4 (Vib-MAE Pretraining) Verdict

**Date:** 2026-12-20  
**Plan:** `multi_dataset_fault_detection_plan_revised_new.md`

## 1. Setup
- Pretrained `VibMAE` (75% patch masking, 20 epochs, `MSE: 0.1416 → 0.0918` in `226.8s`) across `168,316` windows from 17 dev datasets (15 labeled + `xjtu_sy` `45,464` + `unsw` `1,272`; `paderborn_ldm` skipped due to 29 GiB worker RAM limit).
- Fine-tuned `InContextCrossAttnTransformer` initialized from `VibMAE` for 30 epochs across all 12 LOGO groups (seed 0).

## 2. Results vs Scratch-Trained Models
| Model | Regime | `fault_bacc` | `AUC` | `worst_FA` | `rec_IR` | `rec_OR` | `rec_Ball` | `rec_Cage` |
|---|---|---|---|---|---|---|---|---|
| `InContextCrossAttnTransformer` (scratch, 30ep) | CG | **`0.3550`** | `0.6324` | `0.1213` | `0.4484` | `0.1970` | `0.3762` | `0.0408` |
| `InContextCrossAttnTransformer` (scratch, 30ep) | SC | **`0.2966`** | `0.6507` | `0.1169` | `0.3578` | `0.2098` | `0.3082` | `0.0329` |
| `VibMAE` Fine-Tuned (seed 0) | CG | `0.3289` | **`0.7019`** | `0.1094` | `0.3853` | `0.1806` | **`0.4030`** | **`0.1389`** |
| `VibMAE` Fine-Tuned (seed 0) | SC | `0.2889` | **`0.7196`** | `0.1214` | `0.3121` | **`0.2244`** | **`0.3682`** | **`0.1372`** |

## 3. Gate 4 Verdict
- **FAIL (`-0.026` CG / `-0.008` SC `fault_bacc` vs scratch Transformer; `+0.02` required).**
- Vib-MAE did boost Transformer detection AUC by **`+0.07`** (`0.651 → 0.720` SC; `0.632 → 0.702` CG) and improved Ball/Cage recall, but scratch-trained models remain the Path 2 winners (`RefConditionedConvNeXt` for detection at `0.807` SC / `0.725` CG AUC; `InContextCrossAttnTransformer` for typing at `0.355` CG `fault_bacc`).
