# 41. Phase 5 Path 2: High-Variety Multi-Dataset Episodic Setup & Gate 0

**Created:** 2026-12-17  
**Plan:** `multi_dataset_fault_detection_plan_revised_new.md`

## 1. Unified Bank Consolidation (`p5bank-v1`)
- Built `scripts/analysis/p5_bank_build.py` covering **18 complete datasets** on `/mnt/vault` (native rate capped at `51.2 kHz`, 7 canonical bands, View 1: 135 geometry-free order bins, View 2: 17 geometry-aligned `V2_NAMES`, multi-channel consensus tensors for 7 multi-channel rigs).
- **Gate 0 Parity (`scripts/analysis/p5_bank_parity.py`):**
  - `0` cross-dataset duplicate hashes across `16,342` records (confirming `seu` vs `cwru` clean).
  - Exact `±0.0000` SC AUC parity against `notes/40` (`WP31 multi 51200`) on all 7 matching single-channel `*_hr` datasets (`jnu_hr`, `sqv_hr`, `mafaulda_hr`, `saarland_hr_full`, `upm_a_hr`, `upm_b_hr`, `upm_c_hr`).
- **Path 1 Benchmark (`scripts/analysis/p5_step1_baseline.py`):**
  - Diagnosed `sdust` P2 FA blow-up (`band 4` `[6.5–10 kHz]` `fa_worst=0.425`) and `upm_*` high-band AUC drops.
  - Across all 15 scorable datasets, `topk5` improves SC AUC (`0.7976 → 0.8371`) and lowers P2 worst-unit FA (`0.0889 → 0.0568`).

## 2. Path 2 Episodic STFT Cache & Gate 0
- Built `scripts/analysis/p5_path2_cache.py` extracting `(2, 64, 64)` `float16` multi-resolution log-STFTs (`n_fft=256` + `n_fft=2048` at `25.6 kHz` common grid) onto `/home/homa/work/cache_p2_stft/` for all 18 datasets (`122,593` labeled windows across 12 LOGO groups + unlabeled RTF trajectories `paderborn_ldm`, `xjtu_sy`, `unsw`).
- Implemented `src/domain_adaptation/data/p5_episodic.py`:
  - Uniform source-group sampling + condition-gap (`cg_prob=0.7`) `K=8` healthy support sampling.
  - GPU-batched **Coherent Transfer-Path Randomization** (smooth random log-EQ curve applied identically to query and all `K` support windows) + **30% Geometry-Token Dropout**.
- **Gate 0 (`scripts/analysis/p5_path2_gate0.py`):**
  - Zero cross-group leakage (`G01_cwru` excluded; 11 train groups, 22 units).
  - Throughput on RTX 3090: **2,368.3 episodes/sec** (target `>500`).
