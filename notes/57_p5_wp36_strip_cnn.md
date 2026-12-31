# Note 57 — WP36 (Step 2 & 3): Geometry-Aligned Strip-CNN + Cross-Strip Attention

**Date:** 2026-12-31  
**Implementation:** `src/domain_adaptation/models/strip_cnn.py`  
**Scripts:** `scripts/analysis/p5_wp36_strip_cnn.py` (v1), `scripts/analysis/p5_wp36_strip_v2.py` (v2)  
**Outputs:** `outputs/p5/wp36_strip_cnn/logo_strip_3cls.csv`, `logo_strip_v2_3cls.csv`, `logo_strip_v2_4cls.csv`

---

## 1. Architecture & Iterations
1. **v1 (`StripCrossAttnNet`, 6-band input channels):**
   - Extracts 4 aligned 2D local order strips (`BPFO, BPFI, BSF, FTF`: `5 harmonics × 33 bins covering ±0.5 orders × 6 bands up to 48 kHz`) with shared 2D ConvNeXt strip encoder + Cross-Strip Self-Attention + Cosine Prototype + Multi-label Sigmoid heads.
   - **Result:** `0.6796` CG (`strip_cos_det`, `rec_IR = 0.8557`), `0.5462` SC.
   - **Diagnosis:** Feeding 6 bands as `Conv2d` input channels caused a domain shift between `12 kHz` rigs (only 3 active bands) and `40–51.2 kHz` rigs (all 6 bands active).
2. **v2 (`BandInvariantStripNet`, `top2` band collapse + `shape_36` fusion):**
   - Collapses active bands via `top2` *before* the shared Strip-CNN (`1-channel` strip invariant to sampling rate) and fuses Cross-Strip Attention with 36-D strip-shape features (`2×BSF` parity fix + 20-harmonic L2 shape).

---

## 2. 10-Group LOGO Results (`WP36 v2` vs `WP32 v17`)

| Regime | Model | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` | `rec_Cage` |
|---|---|---:|---:|---:|---:|---:|
| **CG** (ungated) | **`WP36 v2` (`v2_ens50_det`, 3-cls)** | **0.6864** | **0.8823** | 0.7429 | **0.6356** | 0.00 |
| **CG** (`margin >= 0.15`, `87.6%` cov) | **`WP36 v2` (`v2_ens50_det`, 3-cls)** | **0.6929** | **0.9087** | **0.7605** | 0.6147 | 0.00 |
| **CG** (ungated) | `WP32 v17` (`ens50_det` / `cos_mlp_det`) | 0.6437 / 0.6673 | 0.7463 | 0.7434 | 0.5955 | 0.00 |
| **SC** (ungated) | `WP36 v2` (`v2_adp_det` / `v2_ens50_det`) | 0.6239 / 0.6080 | 0.7261 | 0.7577 | 0.6129 | 0.00 |
| **SC** (ungated) | **`WP32 v17` (`ens50_det`)** | **0.7382** | **0.8082** | **0.9371** | 0.5932 | 0.00 |
| **CG** (4-cls `+ Cage`) | `WP36 v2` (`v2_ens50_det`, 4-cls) | 0.6420 | 0.8093 | 0.7291 | 0.5601 | 0.00 |
| **SC** (4-cls `+ Cage`) | `WP36 v2` (`v2_adp_det`, 4-cls) | 0.5711 | 0.7134 | 0.6557 | 0.5197 | **0.2097** |

### Key Takeaways
- **`WP36 v2` sets a new Condition-Gap (CG) best (`0.6864` ungated, `0.6929` at `87.6%` coverage)**, with standout unseen-rig CG scores on `G18_upm` (`0.9894`), `G05_mfpt` (`1.0000`), `G15_sdust` (`0.9476`), and `G17_nln_emp` (`0.7778`).
- **`WP32 v17` (`shape_44`) remains stronger on Same-Condition (`0.7382` SC / `0.7939` gated)** because its 44-D physics vector resists overfitting on `G03_spectraquest` and `G12_saarland`.
- **Multi-label 4-class (`+ Cage`):** Recovers `0.2097` Cage recall on SC (`v2_adp_det`), while 3-class remains higher overall due to `1X/2X` low-frequency leakage into `FTF (0.4×)`.
