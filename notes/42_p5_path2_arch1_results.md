# 42. Phase 5 Path 2: Step 1 (Naive Control), Step 2 (RefConditionedConvNeXt), & Step 3 (Early Transformer) Report

**Date:** 2026-12-17 (updated 2026-12-20)  
**Plan:** `multi_dataset_fault_detection_plan_revised_new.md`  
**Code:** `src/domain_adaptation/models/p5_models.py`, `src/domain_adaptation/data/p5_episodic.py`, `scripts/analysis/p5_path2_train.py`

## 1. Step 1: Naive Classifier Control (`NaiveConvNeXt`, 12 LOGO groups × 3 seeds)
Query-only 2D ConvNeXt without healthy support conditioning (with coherent EQ augmentation):
- **SC:** `fault_bacc = 0.2291`, `all_bacc = 0.2885`, `AUC = 0.5672`, `worst_FA = 0.1026`
  - Per-class recall: `IR = 0.2719`, `OR = 0.2599`, `Ball = 0.1376`, `Cage = 0.0031`
- **CG:** `fault_bacc = 0.2182`, `all_bacc = 0.2841`, `AUC = 0.5780`, `worst_FA = 0.0978`
  - Per-class recall: `IR = 0.2871`, `OR = 0.2485`, `Ball = 0.1393`, `Cage = 0.0035`

**Conclusion (Gate 1):** Confirms that even on a 12-group high-variety bank, standard query-only deep learning collapses to near-random (`~0.22` 4-class balanced accuracy) on unseen machines.

## 2. Step 2: Architecture 1 (`RefConditionedConvNeXt`, 12 LOGO groups, seed 0)
Key fixes discovered during Step 2:
- **Temporal Nyquist fix:** Pooling 1s STFTs to `64×64` capped modulation Nyquist at `32 Hz`, aliasing bearing impact rates (`75–640 Hz`). Rebuilt Path 2 cache (`scripts/analysis/p5_path2_cache.py`) as **16-revolution angle-aligned `(1, 24, 512)` log-STFTs** (`n_fft=128, hop=8` at `25.6 kHz` → `1600 Hz` frame-rate Nyquist → `16 orders` modulation Nyquist at all speeds) and added a differentiable latent `rfft` order branch (`order_net`).
- **Numerical stability:** Switched to `bfloat16` with clamped residual std (`sd_s.clamp(min=0.05)`) and normalized residual (`clamp(diff / sd_s, -10, 10)`) after FP16 `GradScaler` overflowed.

### Aggregate Results vs Naive Control & Path 1 (`v1.1` physics typing, 7 geometry-known sets)
| Model | Regime | `fault_bacc` (4-way) | `AUC` | `worst_FA` | `rec_IR` | `rec_OR` | `rec_Ball` | `rec_Cage` |
|---|---|---|---|---|---|---|---|---|
| `NaiveConvNeXt` (3 seeds) | SC | `0.2291` | `0.5672` | `0.1026` | `0.2719` | `0.2599` | `0.1376` | `0.0031` |
| `NaiveConvNeXt` (3 seeds) | CG | `0.2182` | `0.5780` | `0.0978` | `0.2871` | `0.2485` | `0.1393` | `0.0035` |
| Path 1 `v1.1` Physics (7 geom sets) | SC | `0.3798` | — | — | `0.1742` | `0.6261` | `0.1607` | `0.1837` |
| Path 1 `v1.1` Physics (7 geom sets) | CG | `0.3004` | — | — | `0.1310` | `0.6594` | `0.1189` | `0.1431` |
| `RefConditionedConvNeXt` (s0, geom) | SC | `0.2689` | `0.8078` | `0.0896` | `0.6710` | `0.0893` | `0.0367` | `0.0705` |
| `RefConditionedConvNeXt` (s0, geom) | CG | `0.3239` | `0.7335` | `0.1072` | `0.6657` | `0.1739` | `0.1029` | `0.0122` |
| `RefConditionedConvNeXt` (s0, nogeom) | SC | `0.2656` | **`0.8391`** | **`0.0888`** | `0.6813` | `0.0501` | `0.0277` | `0.1975` |
| `RefConditionedConvNeXt` (s0, nogeom) | CG | **`0.3436`** | `0.7422` | `0.1072` | `0.6749` | `0.1501` | `0.1093` | `0.2478` |

### Per-Group Highlights (`convnext_v2_s0`, geom, seed 0)
- `G01_cwru`: SC `bacc=0.187, auc=1.000` | CG `bacc=0.218, auc=1.000`
- `G02_paderborn`: SC `bacc=0.529, auc=0.702` | CG `bacc=0.422, auc=0.734`
- `G03_spectraquest`: SC `bacc=0.322, auc=0.701` | CG `bacc=0.379, auc=0.710`
- `G05_mfpt`: SC `bacc=0.059, auc=0.754` | CG `bacc=0.551, auc=0.922`
- `G10_dirg`: SC `bacc=0.114, auc=0.775` | CG `bacc=0.470, auc=0.585`
- `G12_saarland`: SC `bacc=0.434, auc=0.829` | CG `bacc=0.220, auc=0.603`
- `G15_sdust`: SC `bacc=0.161, auc=0.919` | CG `bacc=0.150, auc=0.860`
- `G16_jnu`: SC `bacc=0.193, auc=1.000` | CG `bacc=0.098, auc=0.784`
- `G17_nln_emp`: SC `bacc=0.290, auc=0.717` | CG `bacc=0.327, auc=0.635`
- `G18_upm`: SC `bacc=0.349, auc=0.847` | CG `bacc=0.386, auc=0.624`
- `G20_arkansas`: SC `bacc=0.250, auc=nan` | CG `bacc=0.250, auc=nan`
- `G21_seu`: SC `bacc=0.340, auc=0.641` | CG `bacc=0.417, auc=0.611`

## 3. Step 3 Preliminary: Architecture 2 (`InContextCrossAttnTransformer`, 12 epochs, seed 0)
Even undertrained at 12 epochs (`train_acc = 0.64–0.73`), `InContextCrossAttnTransformer` (SupCon + Cosine Prototype head) eliminated the `IR` majority-class bias:
- **SC:** `fault_bacc = 0.3415` (`nogeom 0.3399`), `AUC = 0.6096` (`rec_IR=0.484, rec_OR=0.173, rec_Ball=0.296, rec_Cage=0.256`)
- **CG:** `fault_bacc = 0.3635` (`nogeom 0.3569`), `AUC = 0.6429` (`rec_IR=0.548, rec_OR=0.137, rec_Ball=0.284, rec_Cage=0.229`)

*(A 30-epoch run `20261217-122611_p5-p2-xformer-30ep` was interrupted when the rental GPU server shut down.)*

## 4. Key Takeaways & Next Steps
1. **Healthy-support conditioning works:** Zero-shot detection AUC jumped `+0.24` to `+0.27` over `NaiveConvNeXt` (`0.567 → 0.808–0.839` SC) with `worst_FA` near the `0.10` conformal target (`0.089` SC, `0.107` CG).
2. **Next fix for `RefConditionedConvNeXt`:** Replace the linear `classifier` + standard `CrossEntropyLoss` with the **Cosine Prototype head + SupCon loss** (or inverse-frequency class weights) to fix the `IR` majority-class bias while keeping its `0.81–0.84` detection AUC, then run 5 seeds + `--no-support` / `--no-eq` ablations.
