# Note 55 — WP32 v17: Fixing `SDUST 6205` (`Z=10`) Lifts `G15_sdust` `0.385 → 0.920` & 11-Group LOGO to `0.794` SC / `0.728` CG Gated

**Date:** 2026-12-23  
**Diagnostic script:** `scripts/analysis/p5_geom_diag_weak3.py` (run `20261223-111620_p5_geom_diag_weak3`)  
**Benchmark run:** `20261223-112632_p5_geom_11grp_sdustfix` (`scripts/analysis/p5_geom_11grp_nln_jnu.py`)

---

## 1. Root Cause Found on `G15_sdust`
In `p5_geom_diag_weak3.py`, `720 / 720` (`100%`) of `G15_sdust` `OR` windows had `ir_max = 8.98` vs `or_max = 1.78`. Inspecting `sdust_hr_full` envelope spectra at `2000 rpm` (`IF0.2_2000_0`, `OF0.2_2000_0`, `RF0.2_2000_0`) revealed:
- **OR (`OF0.2`):** `4.08×` (`2× = 8.16×`), **not** `3.58×`
- **IR (`IF0.2`):** `5.86×` (`2× = 11.73×`), **not** `5.42×`
- **Ball (`RF0.2`):** `2×BSF = 5.10×` with `±FTF (0.41×)` sidebands at `4.71×` and `5.52×`

The `SDUST` test bearing has **`Z = 10` rolling elements (`d = 7.28, D = 38.5` → `BPFO = 4.06, BPFI = 5.94, 2×BSF = 5.10`)**, not `Z = 9`. Updated `src/domain_adaptation/bearings.py` and rebuilt `sdust_hr_full` (`156M`).

---

## 2. 11-Group LOGO Impact (`shape_44 + top2_bctr`)

| Regime | Method | Before (`Z=9`) | After (`Z=10`) | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---:|---:|---:|---:|---:|
| **SC** (10 groups) | `ens50_det` | 0.6967 | **0.7382** (`+0.0415`) | **0.8082** | **0.9371** | 0.5932 |
| **SC** (`margin >= 0.45`, `75.6%` cov) | `ens50_det` | 0.7593 | **0.7939** (`+0.0346`) | **0.8647** | **0.9686** | 0.6074 |
| **CG** (9 groups) | `cos_mlp_det` | 0.6281 | **0.6673** (`+0.0392`) | **0.7463** | **0.7434** | 0.5955 |
| **CG** (`margin >= 0.45`, `77.3%` cov) | `ens50_det` | 0.6855 | **0.7282** (`+0.0427`) | **0.7576** | **0.7941** | **0.7184** |

### Per-Group Highlights
- **`G15_sdust`:** CG `0.3854 → 0.9204` (`+0.535`), SC `0.4247 → 0.9116` (`wp32c_det`, `+0.487`)!
- **`G03_spectraquest`:** CG `0.6318 → 0.8541` (`cos_mlp_det`).
- **`G10_dirg`:** CG `0.5105 → 0.5885` (`wp32c_det`).
- **`G02_paderborn` (`0.9649` SC), `G05_mfpt` (`1.0000` SC / `0.9853` CG), `G12_saarland` (`0.9767` SC), `G18_upm` (`0.9716` SC).**
- **Sealed IMS (`det_ens`):** `T1_B3` IR (`1.000`), `T1_B4` Ball (`1.000`), `T3_B3` OR (`1.000`), `T2_B1` Ball/OR tie (`0.500`).
