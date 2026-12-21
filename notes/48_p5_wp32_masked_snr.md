# 48. Phase 5 (`WP32` v7–v9): Fault-Order-Masked Local Background + Speed-Refinement Ablation

**Date:** 2026-12-21  
**Script:** `scripts/analysis/p5_geom_snr_clean.py`

## 1. Ablation: Fault-Order-Masked Background vs Per-Window Speed Refinement
When computing `snr(c)`, excluding a `±0.12`-order guard band around ALL target fault orders (`BPFO×1..5`, `BPFI×1..5`, `BSF×1..3`, `1X..3X`) prevents adjacent fault orders (e.g., `IMS` `BPFO=7.76` vs `2×BSF=8.34`) from contaminating each other's local background median.

We also ablated per-window tacholess `refine_rpm` (`estimate_shaft_hz`):
- **With `refine_rpm=True` (`±10%` or `[-3%, +1%]`):** Per-window `f_est` jitter smeared the healthy reference `(mu, sd)` and dropped LOGO `fault_bacc` by `0.10–0.14` (`0.662 → 0.559` SC, `0.573 → 0.502` CG).
- **With `do_refine=False` (nominal RPM / measured `phase_revs` + Masked-BG):** Achieved our **best LOGO zero-shot fault typing**:

| Regime | Method | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---|---|---|---|
| **SC** | `v1.1_physics` (baseline) | `0.3682` | `0.1742` | `0.6205` | `0.1607` |
| **SC** | `phys_v7_det` (Masked-BG physics) | `0.6070` | `0.7266` | `0.7277` | `0.2901` |
| **SC** | `wp32c_v7_det` (Target Transplant) | `0.6584` | `0.6357` | **`0.7223`** | `0.6143` |
| **SC** | **`cos_mlp3_v7_det` (5-seed CosineMLP3)** | **`0.6619`** | `0.6296` | `0.7065` | **`0.6567`** |
| **CG** | `v1.1_physics` (baseline) | `0.2633` | `0.1310` | `0.6143` | `0.1189` |
| **CG** | **`phys_v7_det` (Masked-BG physics)** | **`0.5725`** | **`0.7429`** | **`0.6702`** | `0.3066` |
| **CG** | `wp32c_v7_det` (Target Transplant) | `0.5678` | `0.6400` | `0.6237` | **`0.4458`** |

Per-group CG (`wp32c_v7_det` / `cos_mlp3_v7_det`): every single group exceeds `0.41`:
`G01_cwru = 0.555`, `G02_paderborn = 0.581`, `G03_spectraquest = 0.506`, `G05_mfpt = 0.978`, `G10_dirg = 0.474`, `G15_sdust = 0.489`.
