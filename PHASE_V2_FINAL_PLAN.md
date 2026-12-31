# 3-Phase Plan to Finalize & Ship the Zero-Shot Fault Diagnosis System

**Date:** 2026-12-31  
**Baseline Entering Phase 1:**
- `WP32 v17` / `WP37` (`ZeroShotFaultTyper` `shape_44` + `ens50_rec_conf`): `0.7058` SC / `0.6850` CG on 11 groups (`0.7335` SC / `0.7068` CG gated); **4/4 on Sealed IMS** when gated by `order_snr > 2.5`.
- `WP36 v2` (`BandInvariantStripNet`): `0.6731`–`0.6864` CG (`rec_IR = 0.875–0.882`), `0.5549`–`0.6239` SC; `4-class` `+ Cage` baseline.
- `HybridDiagnosisPipeline` (`v2.0`): `1.0000` AUC on Sealed `wind_turbine` (`97.6 kHz`), but `gate_mode="union"` diluted `IMS T2_B1` / `T3_B3` (`OR -> IR`) and in-sample `Path1TopK5Detector` calibration caused `FA = 1.000` on `wind_turbine` healthy test split.

---

## Phase 1: Upgrade & Verify `HybridDiagnosisPipeline` (`v2.1`)
1. **Decouple Detection from Typing (`gate_mode="decoupled"` default):**
   - Keep full anomaly detection sensitivity (`is_faulty = p1_det | tres.det_mask`).
   - Restrict fault typing to windows with clear bearing order harmonics (`type_eligible = tres.det_mask`, i.e., `order_snr > det_z_thr`), returning `"Fault (Unresolved Type)"` when an anomaly is detected without clear order lines.
   - Aggregate recording-level probabilities using **Filtered Confident Recording Aggregation** (`conf_mask = type_eligible & (margin >= margin_thr)`).
2. **Cross-Fitted Out-of-Sample Calibration in `Path1TopK5Detector`:**
   - Compute healthy reference scores `sr` via 5-fold cross-fitting (`mu, sd` fit on `4/5` of `healthy_windows`, scored on the held-out `1/5`) so `conformal_threshold(sr, alpha=0.05)` reflects true out-of-sample variance and eliminates inflated false alarms (`wind_turbine`).
3. **Verify:**
   - Update & run `pytest tests/test_zero_shot_typer.py tests/test_hybrid_pipeline.py`.
   - Re-run Sealed Exam (`wind_turbine` + `IMS` 4 cases) on the GPU server to confirm **4/4 on IMS** + **1.000 AUC & controlled FA on `wind_turbine`**.

---

## Phase 2: Smart Regime-Aware `StripNet + Shape44` & `4-Class` Evaluation
1. **Test `BandInvariantStripNet` with `shape_44` (instead of `shape_36`)** and **Regime/Confidence-Aware Routing** between `StripNet` (Condition-Gap / `IR` specialist) and `ZeroShotFaultTyper` (`shape_44`, Same-Condition / `OR` & `Ball` specialist).
2. **Compare `v2.1` vs `v2.2` (Regime-Aware / StripNet)** on the 11-group LOGO benchmark (`SC` & `CG`) and Sealed Exam (`IMS` + `wind_turbine`), and select the winning final architecture.

---

## Phase 3: Productionize, Document, Update HTML Report, Backup, Push & Shut Down Server
1. **Make the selected winning architecture the default** in a clean, unified production-ready pipeline (`src/domain_adaptation/`) with unit tests passing.
2. **Document** all final results (`notes/` + repository docs) and **update the complete plain-language HTML report** with the final architecture, `WP36`–`WP38` & Phase 1–2 findings, and sealed exam results.
3. **Back up** any needed artifacts/checkpoints from the computational server to the storage server (`/mnt/vault`), **commit and push** everything cleanly to `origin`, and **shut down the GPU server** (`./remote/box down`).
