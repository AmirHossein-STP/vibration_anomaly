# Phase 2 (WP39): `BandInvariantStripNet(shape_44)` & Margin-Routing Architecture Selection

**Date:** 2026-12-31  
**Script:** [scripts/analysis/p5_wp39_phase2_strip44_routing.py](file:///Users/stp/projects/vibration_anomaly_detection/scripts/analysis/p5_wp39_phase2_strip44_routing.py)  
**Outputs:**
- [outputs/p5/wp39_phase2/logo_11grp_strip44_routing.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp39_phase2/logo_11grp_strip44_routing.csv)
- [outputs/p5/wp39_phase2/logo_11grp_strip44_gating.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp39_phase2/logo_11grp_strip44_gating.csv)
- [outputs/p5/wp39_phase2/sealed_ims_phase2.csv](file:///Users/stp/projects/vibration_anomaly_detection/outputs/p5/wp39_phase2/sealed_ims_phase2.csv)

---

## 1. 11-Group LOGO Comparison (`StripNet(shape_44)` vs `Shape44` vs Margin Routing)

| Regime | Method | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---:|---:|---:|---:|
| **CG** | **`strip44_rec_conf`** | **0.6743** | **0.8364** | **0.8165** | 0.5382 |
| **CG** | `route_max_rec_conf` | 0.6572 | 0.7238 | 0.7983 | 0.6181 |
| **CG** | `s44_ens_rec_conf` | 0.6495 | 0.6073 | 0.7921 | **0.7345** |
| **CG** | `route_wt_rec_conf` | 0.6391 | 0.7156 | 0.8022 | 0.5485 |
| **SC** | **`s44_ens_rec_conf`** | **0.6549** | **0.6502** | **0.7751** | **0.7349** |
| **SC** | `route_wt_rec_conf` | 0.5937 | 0.5979 | 0.7686 | 0.6599 |
| **SC** | `route_max_rec_conf` | 0.5895 | 0.5975 | 0.7671 | 0.6470 |
| **SC** | `strip44_rec_conf` | 0.5565 | 0.5672 | 0.7623 | 0.5883 |

---

## 2. Sealed `IMS` Exam (`Rexnord ZA-2115`, `order_snr > 2.5` Gate)

| Case | True | `n_det` (`/25`) | `s44` (`Shape44`) | `str44` (`StripNet`) | `route_max` | `route_wt` |
|---|---|---:|---|---|---|---|
| `T1_B3` | **IR** | 3 / 25 | **IR** (`0.67`) | **IR** (`0.67`) | **IR** (`0.67`) | **IR** (`0.67`) |
| `T1_B4` | **Ball** | 24 / 25 | **Ball (`1.00`)** | **Ball (`1.00`)** | **Ball (`1.00`)** | **Ball (`1.00`)** |
| `T2_B1` | **OR** | 2 / 25 | **OR (`0.50`)** | Ball (`0.50`) | Ball (`0.50`) | Ball (`0.50`) |
| `T3_B3` | **OR** | 1 / 25 | **OR (`1.00`)** | **OR (`1.00`)** | **OR (`1.00`)** | **OR (`1.00`)** |

---

## 3. Architecture Selection Decision (Entering Phase 3)
- **Selected Production Default:** **`HybridDiagnosisPipeline v2.1`** (`Path1TopK5Detector` with 5-fold cross-fitted conformal calibration + `ZeroShotFaultTyper` `shape_44` with `gate_mode="decoupled"` and Filtered Confident Recording Aggregation).
  - **Why:** It is the only architecture achieving **4 / 4** on Sealed `IMS` (`order_snr > 2.5` gate; `3/3` non-abstained + `1` safe `Abstain` in `v2.1` end-to-end), **1.0000 AUC** (`FA = 0.200`) on Sealed `wind_turbine` (`97.6 kHz`, `geom=None`), and **0.7058 SC / 0.6850 CG** (`0.7335` SC / `0.7068` CG gated) on the full 11-group `WP37` benchmark.
- **Role of `BandInvariantStripNet` (`strip_cnn.py`):** Kept in `src/domain_adaptation/models/strip_cnn.py` as an optional **Condition-Gap / `IR` specialist** (`0.6743`–`0.6864` CG, `83.6%–88.2%` IR recall) and `4-class` `+ Cage` research baseline, rather than replacing `shape_44` as default.
