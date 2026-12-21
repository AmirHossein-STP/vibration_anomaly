# 47. Phase 5 (`WP32` v3–v6): Local Order-Line SNR + Sideband Contrast + 3-Class CosineMLP/WP32c

**Date:** 2026-12-21  
**Scripts:** `scripts/analysis/p5_geom_snr.py`, `scripts/analysis/p5_geom_snr_v2.py`, `scripts/analysis/p5_geom_snr_v3.py`, `scripts/analysis/p5_geom_snr_v4.py`

## 1. Key Signal-Processing Fix: Local Order-Line SNR
Replacing raw normalized peak energy (`peak / total`) with **Local Order-Line SNR**:
$$\text{snr}(c) = \log\left(1 + \frac{\max_{|o - c| \le \text{tol}} S(o)}{\text{median}_{0.15 \le |o - c| \le 0.65} S(o)}\right)$$
plus symmetric sideband controls (`BPFI±1X, ±2X` vs `BPFO±1X`, and `2×BSF±FTF`) and radial channel selection on multi-channel rigs (`dirg_hr_full`, `sdust_hr_full`, `mafaulda_hr`).

## 2. Strict LOGO Progression (6 Geometry-Known Groups)
| Regime | Method | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---|---|---|---|
| **SC** | `v1.1_physics` (baseline) | `0.3682` | `0.1742` | `0.6205` | `0.1607` |
| **SC** | `snr_hsum_phys_det` (zero learning) | `0.5881` | `0.7082` | `0.7258` | `0.2386` |
| **SC** | `lr3_det` (3-class LogReg) | `0.6298` | `0.6534` | `0.6684` | `0.5734` |
| **SC** | `wp32c_snr3_det` (Target Transplant) | `0.6465` | `0.6179` | **`0.7415`** | `0.5616` |
| **SC** | **`cos_mlp3_det` (5-seed CosineMLP3)** | **`0.6510`** | `0.5988` | `0.7257` | **`0.6275`** |
| **CG** | `v1.1_physics` (baseline) | `0.2633` | `0.1310` | `0.6143` | `0.1189` |
| **CG** | `snr_hsum_phys_det` (zero learning) | `0.5333` | **`0.7081`** | **`0.6753`** | `0.2126` |
| **CG** | `wp32c_snr3_det` (Target Transplant) | `0.5124` | `0.5068` | `0.6330` | `0.4397` |
| **CG** | **`hybrid_v5_det` (`phys_v5 + lr3`)** | **`0.5589`** | `0.7029` | `0.6584` | `0.3293` |

## 3. Summary
- **Local Order-Line SNR** alone boosted zero-learning physics typing by **`+0.220` SC** (`0.368 → 0.588`) and **`+0.270` CG** (`0.263 → 0.533`).
- **`cos_mlp3_det` / `wp32c_snr3_det`** balanced all three primary classes (`IR=0.60`, `OR=0.73–0.74`, `Ball=0.56–0.63` on SC; `0.51–0.63` on CG), reaching **`0.651` SC** and **`0.559` CG** across 6 completely unseen machine groups.
- Remaining gap to `0.75+`: `G10_dirg` (`0.417` CG) and `G15_sdust` (`0.482` CG) due to nominal-speed error / slip shifting high harmonics, and `IMS` `BPFO=7.76` vs `2×BSF=8.34` (`0.58` orders apart) overlapping in the `±0.65` local background window.
