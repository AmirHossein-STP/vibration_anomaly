# 49. Phase 5 (`WP32` v10): Multi-Channel Consensus + 7-Group LOGO Zero-Shot Typing

**Date:** 2026-12-21  
**Script:** `scripts/analysis/p5_geom_snr_mc.py`

## 1. Setup
- Added **`saarland_hr_full` (`NU206-E-XL-TVP2`: `Z=13, d=9.0, D=46.5`)** to `src/domain_adaptation/bearings.py`, expanding the geometry-known LOGO bank to **7 groups** (`G01_cwru`, `G02_paderborn`, `G03_spectraquest`, `G05_mfpt`, `G10_dirg`, `G12_saarland`, `G15_sdust`).
- On multi-channel rigs (`dirg_hr_full` 6ch, `sdust_hr_full` 6ch, `saarland_hr_full` 3ch, `mafaulda_hr` 2ch), each axis is z-scored independently against its own healthy baseline and fused via **cross-channel median consensus**.

## 2. Strict 7-Group LOGO Results
| Regime | Method | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---|---|---|---|
| **SC** | `phys_mc_det` | `0.6313` | `0.7304` | `0.7327` | `0.2298` |
| **SC** | `hybrid_mc_det` | `0.6629` | **`0.7349`** | **`0.7244`** | `0.3682` |
| **SC** | `wp32c_mc_det` (Target Transplant) | `0.6947` | `0.7078` | `0.7046` | `0.5798` |
| **SC** | **`cos_mlp3_mc_det` (5-seed CosineMLP3)** | **`0.7140`** | `0.7136` | `0.6879` | **`0.6767`** |
| **SC** | `cos_mlp3_mc_rec` (recording-level) | `0.6853` | `0.6774` | `0.5584` | **`0.7610`** |

- **`G12_saarland` SC:** `cos_mlp3_mc_det` achieved **`0.9769`** (`97.7%` IR accuracy), confirming `NU206-E-XL-TVP2` geometry.
- **CG (`6` groups excluding `saarland` `A→B/C` mounting-position shift):** `wp32c_mc_det = 0.562` (`G02_paderborn = 0.6226`, `G01_cwru = 0.5403`, `G03 = 0.4194`, `G05_mfpt = 0.9143`, `G10_dirg = 0.4729`, `G15_sdust = 0.3970`), `cos_mlp3_mc_det = 0.549` (`G10_dirg = 0.5150`, `G15_sdust = 0.4255`). *(On `saarland` CG, `pos A` baseline does not cover `pos B/C` sensor relocation, giving `0.024`.)*
