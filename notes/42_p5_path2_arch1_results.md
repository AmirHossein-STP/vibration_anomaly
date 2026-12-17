# 42. Phase 5 Path 2: Step 1 (Naive Control) & Step 2 (RefConditionedConvNeXt) Results

**Date:** 2026-12-17  
**Plan:** `multi_dataset_fault_detection_plan_revised_new.md`

## 1. Step 1: Naive Classifier Control (`NaiveConvNeXt`, 12 LOGO groups × 3 seeds)
Query-only 2D ConvNeXt without healthy support conditioning (with coherent EQ augmentation):
- **SC:** `fault_bacc = 0.2291`, `all_bacc = 0.2885`, `AUC = 0.5672`, `worst_FA = 0.1026`
  - Per-class recall: `IR = 0.2719`, `OR = 0.2599`, `Ball = 0.1376`, `Cage = 0.0031`
- **CG:** `fault_bacc = 0.2182`, `all_bacc = 0.2841`, `AUC = 0.5780`, `worst_FA = 0.0978`
  - Per-class recall: `IR = 0.2871`, `OR = 0.2485`, `Ball = 0.1393`, `Cage = 0.0035`

**Conclusion (Gate 1):** Confirms that even on a 12-group high-variety bank, standard query-only deep learning collapses to near-random (`~0.22` 4-class balanced accuracy) on unseen machines.

## 2. Step 2: Architecture 1 (`RefConditionedConvNeXt`, 12 LOGO groups, seed 0)
Key fix discovered during Step 2:
- Pooling 1s STFTs to `64×64` capped modulation Nyquist at `32 Hz`, aliasing bearing impact rates (`75–640 Hz`). Rebuilt Path 2 cache as **16-revolution angle-aligned `(1, 24, 512)` log-STFTs** (`16 orders` modulation Nyquist at all speeds) and added a differentiable latent `rfft` order branch + `bfloat16` precision.

Results vs Naive Control & Path 1 (`v1.1` physics typing, 7 geometry-known sets: SC `0.3798`, CG `0.3004`):
- **SC (`convnext` / `convnext_nogeom`):** `fault_bacc = 0.2689 / 0.2656`, `AUC = 0.8078 / 0.8391` (`+0.27` vs Naive!), `worst_FA = 0.0896 / 0.0888`
- **CG (`convnext` / `convnext_nogeom`):** `fault_bacc = 0.3239 / 0.3436` (`+0.125` vs Naive, `+0.043` vs Path 1 CG!), `AUC = 0.7335 / 0.7422`, `worst_FA = 0.1072`
- Per-class recall (CG nogeom): `IR = 0.6749`, `OR = 0.1501`, `Ball = 0.1093`, `Cage = 0.2478`.
- **Bottleneck identified:** Standard Cross-Entropy on `RefConditionedConvNeXt` exhibits majority-class `IR` bias (`0.67` recall on `IR` vs `0.11–0.15` on `OR/Ball`). Moving to **Step 3 (`InContextCrossAttnTransformer` with SupCon + Cosine Prototypes)**.
