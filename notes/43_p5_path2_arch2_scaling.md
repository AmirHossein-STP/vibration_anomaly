# 43. Phase 5 Path 2: Step 3 (`InContextCrossAttnTransformer`) & Scaling Curve

**Date:** 2026-12-20  
**Plan:** `multi_dataset_fault_detection_plan_revised_new.md`

## 1. Architecture 2 (`InContextCrossAttnTransformer`, 30 epochs, seed 0)
- **CG:** `fault_bacc = 0.3550` (`nogeom 0.3543`), `AUC = 0.6324` (`nogeom 0.6446`), `worst_FA = 0.1213`
  - Per-class recall: `IR = 0.4484`, `OR = 0.1970`, `Ball = 0.3762`, `Cage = 0.0408` (`nogeom 0.1160`)
- **SC:** `fault_bacc = 0.2966` (`nogeom 0.2918`), `AUC = 0.6507` (`nogeom 0.6674`), `worst_FA = 0.1169` (`nogeom 0.1041`)

## 2. Data-Diversity Scaling Curve (`3 → 6 → 11` source groups, 25–30 ep, seed 0)
| Source Groups | Regime | `fault_bacc` | `AUC` | `rec_IR` | `rec_OR` | `rec_Ball` | `rec_Cage` |
|---|---|---|---|---|---|---|---|
| `3` (`scale_g3`) | CG | `0.2037` | `0.5611` | `0.4656` | `0.0444` | `0.1367` | `0.0652` |
| `3` (`scale_g3`) | SC | `0.1870` | `0.6113` | `0.4344` | `0.0366` | `0.1502` | `0.1139` |
| `6` (`scale_g6`) | CG | **`0.3809`** | `0.6495` | `0.5571` | `0.2745` | `0.3086` | `0.0602` |
| `6` (`scale_g6`) | SC | **`0.3427`** | **`0.7024`** | `0.4639` | `0.3259` | `0.2479` | `0.1056` |
| `11` (`All`) | CG | `0.3550` | `0.6324` | `0.4484` | `0.1970` | **`0.3762`** | `0.0408` |
| `11` (`All`) | SC | `0.2966` | `0.6507` | `0.3578` | `0.2098` | **`0.3082`** | `0.0329` |

**Takeaway:**
- Moving from `3 → 6+` source groups yields a massive `+0.15–0.18` jump in zero-shot `fault_bacc`.
- With `11` groups, 30 epochs × 2,048 episodes only reached `train_acc ≈ 0.78–0.83` (undertrained compared to `0.91` on `scale_g6`), motivating **Step 4 (Self-Supervised Vib-MAE Pretraining)** across all 18 dev datasets (including unlabeled RTF sets `paderborn_ldm`, `xjtu_sy`, `unsw`).
