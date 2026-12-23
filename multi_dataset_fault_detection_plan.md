# Plan: Zero-Shot Target-Fault Detection & Typing Using a High-Variation Multi-Dataset Bank

**Created:** 2026-12-17  
**Target Environment:** RTX 3090 (`95.156.252.155`, 24 GB VRAM, 8 CPU, 29 GB RAM, 73 GB free SSD, 50 GB persistent vault `/mnt/vault` with 33 complete datasets)  
**Core Problem:** Detect and type faults on a **target machine where we have ONLY healthy vibration data** (possibly across limited operating conditions), while leveraging a **large, high-variation bank of healthy + faulty datasets from many other machines**.

---

## 1. Diagnosis of Our Specific Problem (Why Previous Attempts Failed & What Actually Works)

From the evidence ledger in `MASTER_PLAN.md` and `notes/12–40`, five hard facts govern any design:

1. **Raw spectrograms & end-to-end CNNs do not transfer across rigs.** Structural transfer paths (housing resonances, mounting, sensor placement) dominate the signal. Standard domain adaptation (CORAL, MMD, DANN, pseudo-labeling) fails by construction because our target is **healthy-only**—aligning target to a mixed source aligns healthy target data to source faults.
2. **What *does* transfer is physics-aligned relative deviation.** Expressing fault-order envelope spectra (CPW + SES) as deviations (z-scores) against the **target unit's own healthy baseline** achieves 0.869 AUC (same-condition) and 0.779–0.838 AUC (condition-gap) across 18 rigs with zero learning.
3. **Why earlier learned models (Phase 3 meta-learning, Phase 4 B1/B3/B4) failed:**
   - **Under-resolved input:** 12 kHz downsampling cut off high-frequency bearing resonance bands (WP31 showed multi-band 25.6–51.2 kHz jumps SC AUC from `0.829 → 0.891`, with huge gains on JNU `+0.28`, DIRG `+0.21`, MAFAULDA `+0.18`).
   - **Wrong aggregation:** WP31a head-room audit showed `0.885` oracle AUC vs `0.836` max-z (`+0.049` gap, up to `+0.267` on JNU). Simple `max-z` is brittle to single-bin noise spikes (e.g., `sdust` P2 worst-unit FA jumping to `0.625` at high `fs`) and ignores multi-harmonic / sideband structure.
   - **Rig-specific healthy speed response:** Learning global speed slopes across rigs failed because each machine's healthy resonance changes differently with RPM.
4. **The untapped opportunity on our server right now:** We have **33 complete datasets** on `/mnt/vault`, including high-rate multi-channel sets (`dirg_hr_full` 6ch/51.2kHz, `sdust_hr_full` 6ch/25.6kHz, `saarland_hr_full` 3ch/20kHz, `arkansas` 8ch, `nln_emp` 5ch, `unsw`, `seu`, `paderborn_ldm`, `xjtu_sy`, `femto`, `cwru`, `paderborn`, `mfpt`, `jnu_hr`, `sqv_hr`, `mafaulda_hr`, `upm_a/b/c_hr`).
5. **The key insight for using a high-variation dataset bank:**
   Instead of asking a neural network to learn *"what a faulty machine sounds like"* (which never transfers), we use the high-variation bank to learn **two things that *do* transfer**:
   - **A. Multi-band, order-aligned *residual* representation** (`query` relative to `unit's own healthy support`, in multi-band CPW+SES order space), where the network learns **fault-signature patterns** (harmonic combs, sideband spacing, cross-band coherence, broadband vs impulsive energy) rather than raw machine acoustics.
   - **B. Real-fault residual transplantation (data-driven L3):** Extract real fault residuals (in order-envelope / multi-band space) from all source datasets, warp them to a target bearing's fault orders, and inject them onto healthy windows. This turns our 30+ source datasets into a massive, physically grounded training generator for both **detection** and **fault typing** (Inner, Outer, Ball, Cage, Unknown) without ever seeing a target fault.

---

## 2. Hard Evaluation Rules (Non-Negotiable)

Every step below obeys the repository's strict zero-shot discipline:
- **Zero target fault leakage:** No hyperparameter, band, threshold, or model checkpoint is ever selected using target fault labels.
- **Leave-One-Group-Out (LOGO):** Hold out entire labs/rig families (`G01–G19+`, per `notes/33_p4_protocol.md`). Deduplicate any CWRU copies inside `seu` before grouping.
- **Two evaluation regimes per held-out unit:**
  - **SC (Same-Condition):** Healthy reference and test at the same operating condition.
  - **CG / P2 (Condition-Gap / 2-Speed Pooled):** Healthy reference from 1 or 2 speeds only; test on unseen speeds/loads.
- **Metrics:** Window & recording AUC, pAUC (FPR ≤ 0.10), recall at cross-fitted conformal threshold (`α = 0.10`), **worst-unit FA** (critical—per-unit failure is the main failure mode), and typing balanced accuracy (with Ball/Cage reported separately).
- **Replication:** 5 seeds (`0–4`), mean ± sd, last-epoch weights (no early stopping on held-out groups).
- **Sealed Exam (`WP35`):** `wind_turbine` (2 MW real field data) and `ims` (plus `ferrara` / `kaist_rtf` if uploaded) are **strictly untouched** until the final model is frozen.

---

## 3. Step-by-Step Execution Plan

### Step 0: Vault & High-Variation Bank Consolidation (CPU, ~1–2 h)
**Goal:** Build one unified, fingerprinted, high-rate feature & residual cache (`p5bank-v1`) covering all usable complete datasets on `/mnt/vault`.

1. **Space check & cleanup (if needed):** `/mnt/vault` has `3.8 GB` free. If checkpoint/cache space is tight, prune redundant trimmed sets (`dirg_hr`, `sdust_hr`, `saarland_hr` → reclaims `~4.6 GB` while keeping `*_hr_full`).
2. **Audit & unify loaders:** Ensure clean loaders, bearing geometry metadata, and deduplication (especially `seu` vs `cwru`) for all available complete sets:
   - High-rate / multi-channel: `dirg_hr_full`, `sdust_hr_full`, `saarland_hr_full`, `nln_emp`, `arkansas`, `unsw`, `jnu_hr`, `sqv_hr`, `mafaulda_hr`, `upm_a/b/c_hr`.
   - Core benchmarks: `cwru`, `paderborn`, `paderborn_ldm`, `xjtu_sy`, `mfpt`, `seu`, `femto` (for trend/level trigger).
3. **Unified multi-band CPW+SES order-spectrum representation:**
   - Extract **multi-band** envelope order spectra at native rate capped at `25.6 kHz` (and `51.2 kHz` where available):
     - Full whitened band + fixed sub-bands (`[0.5–2], [2–4], [4–6.5], [6.5–10], [10–16], [16–24]` kHz, skipping bands above Nyquist).
   - Two aligned views per window (1 s constant-speed or 20-rev order-tracked for varying speed):
     - **View 1 (Geometry-free):** 135 interpolated order bins (`0.5–20` orders) × `B` bands.
     - **View 2 (Geometry-aligned, when geometry is known):** Relative-tolerance sub-bands (`±5%`) around `BPFO, BPFI, BSF, FTF` × harmonics `1..5` + `±1X, ±2X` sidebands × `B` bands.
   - Store per-channel and channel-aggregated statistics for multi-channel rigs (`dirg_hr_full`, `sdust_hr_full`, `saarland_hr_full`, `nln_emp`, `arkansas`) to test whether multi-axis consistency suppresses false alarms.
4. **Gate 0:** Parity check on the 9 existing sets matches `notes/40` within `±0.002` AUC; zero cross-set duplicate hashes; cache fingerprinted and synced to `/mnt/vault`.

---

### Step 1: Fix the Multi-Band Baseline & Diagnose High-Frequency False Alarms (CPU, ~2–3 h)
**Goal:** Establish a rock-solid non-learned baseline (`v1.2-hand`) before training any neural network, and solve the two failure modes seen in preliminary `WP31` (`sdust` FA blow-up at high `fs`, `upm_*` drops).

1. **Diagnose `sdust` P2 FA (`0.000 → 0.625`) and `upm_*` drops:**
   - Inspect whether high-frequency bands (`>10 kHz`) have non-stationary background noise across speeds or documented-speed errors (as noted for SDUST in `MASTER_PLAN.md`).
2. **Test robust aggregation over `(band × bin)` (zero learning):**
   - Compare `max-z` vs:
     - **Top-k / LogSumExp z** (reduces single-bin spike sensitivity);
     - **Harmonic-comb z** (requires energy at `1×` and `2×` of a candidate order, suppressing isolated structural resonances);
     - **Band-normalized z** (normalize per band before taking max across bands, preventing noisy high-frequency bands from dominating).
   - On multi-channel sets (`*_hr_full`, `nln_emp`, `arkansas`), test **cross-channel consensus** (median or 2nd-highest z across axes).
3. **Run WP30 healthy-data & abstain rule on the expanded bank:**
   - Measure AUC and worst-unit FA vs speed distance from reference (1, 2, 3 speeds) and define a clear **abstain rule** when a target operating speed is too far outside its healthy coverage.
4. **Gate 1:** Lock `v1.2-hand` (the best non-learned multi-band detector + speed/sensor spec) as the benchmark that every learned model in Steps 2–4 must beat.

---

### Step 2: Real-Fault Residual Library & Transplant Augmentation (CPU/GPU, ~2–4 h)
**Goal:** Turn our 30+ diverse source datasets into a **physics-consistent fault generator** that works for any unseen target bearing.

1. **Build the Source Residual Library:**
   - For every faulty window in the training groups, compute its **excess order-envelope residual** `Δ = z_faulty - z_healthy_baseline` (in both geometry-aligned and geometry-free multi-band space), tagged with fault type (`IR, OR, Ball, Cage, Combined`), severity, and band profile.
2. **Physics-Guided Transplantation:**
   - Given any healthy window `H` from a target (or source) unit and a source residual `Δ` from another machine:
     - Warp `Δ`'s fault-order peaks to the target bearing's `BPFO/BPFI/BSF/FTF` (or random plausible orders in geometry-free mode).
     - Apply random **transfer-path EQ** (smooth random gain curve across bands), **order jitter** (`±2%` slip), and **amplitude scaling** (from subtle early fault to severe fault).
     - Inject into `H` to create `(H, H + Δ_warped)` pairs where the **machine's own healthy acoustic signature is identical in both**, so a model can *only* learn fault structure.
3. **Gate 2:** Sanity-check that transplanted windows produce realistic z-score profiles and that a simple classifier trained *only* on `(source healthy)` vs `(source healthy + transplanted residuals)` achieves >0.80 AUC on held-out real faults.

---

### Step 3: Multi-Dataset Learned Detector — Reference-Conditioned Multi-Band Architecture (RTX 3090 GPU, ~4–8 h)
**Goal:** Train a neural model on the RTX 3090 that exploits the **high variation across 15+ lab groups** to beat `v1.2-hand` on both SC and CG folds.

**Why this architecture fits our exact problem:**
- It never takes raw waveforms or raw spectrograms.
- Its input is a **multi-band, order-aligned z-score tensor** `(B_bands × N_orders)` computed relative to the unit's own healthy support set (plus optional summary of the healthy support's variance/bandwidth).
- During training, episodes explicitly pair a query window at condition `c_q` with a healthy support set from a **different condition `c_ref`** (condition-gap episodic training) + **transplanted fault augmentations** (Step 2) + **random band-EQ & speed-drift augmentation**.

**Two candidate architectures (tested cleanly under LOGO, 5 seeds each):**
1. **Model A — Multi-Band Order-CNN + Harmonic Attention (Lightweight, ~1–3M params):**
   - 2D/1D convolutions along the order axis (capturing harmonic combs and `±1X` sidebands) with cross-band attention (learning which frequency bands carry coherent impulsive modulation vs broadband noise).
   - Output: scalar anomaly score + 5-way fault type logits (`Healthy, IR, OR, Ball, Cage`).
   - Loss: Focal/BCE detection loss + CE typing loss + **consistency penalty** (penalize predicting "healthy" when a strong multi-harmonic comb is present, per Shen et al.).
2. **Model B — Reference-Conditioned Residual Transformer / Set Encoder (Expressive, ~5–10M params):**
   - Encodes the query multi-band order spectrum and a set of `K` healthy reference spectra from the same unit (at potentially different speeds), computes cross-attention to subtract out condition-shifted healthy background, and scores the residual.
   - Trained with episodic condition-gap sampling across all 15+ training groups.

**Ablations (one change at a time):**
- Single-band (12 kHz) vs Multi-band (25.6/51.2 kHz)
- Real source faults only vs Real + Transplanted residuals (Step 2)
- Scaling curve: train on `3 → 6 → 10 → All` source groups to verify whether performance is still growing with dataset diversity (decides if self-supervised pretraining is worthwhile).

**Gate 3 (Adoption Gate, per `notes/33 §6`, 5-seed LOGO mean on CG/SC):**
- Mean ΔAUC vs `v1.2-hand` ≥ `+0.03`
- No held-out group drops by more than `-0.02`
- Mean worst-unit FA ≤ `v1.2-hand` + `0.02`
- Real-damage subset (`paderborn` real, `xjtu_sy`, `unsw`, `nln_emp`, `paderborn_ldm`) mean ΔAUC ≥ `0`

---

### Step 4: Transferable Fault Typing Without Target Faults (RTX 3090 GPU, ~3–5 h)
**Goal:** Accurately type `Inner / Outer / Ball / Cage / Unknown` on unseen machines using only target healthy data + geometry.

1. **Baselines:**
   - `v1.1` physics typing (race with highest peak z).
   - `v1.2` multi-band physics typing (includes sidebands, ball/cage families, and an explicit `"unknown"` abstention when no family is dominant).
2. **Transplant-Calibrated Prototype Typer (WP32c):**
   - At target calibration time (healthy data only), transplant source residuals of each fault class (`IR, OR, Ball, Cage`) onto the **target unit's own healthy windows** at the target's known fault orders.
   - Pass them through the frozen Step 3 encoder to form **target-adapted class prototypes** (cosine prototype head).
   - Score incoming faulty windows by cosine similarity to the target-adapted prototypes (with an `"unknown"` threshold).
3. **Gate 4:** ≥ `+0.05` balanced typing accuracy over `v1.1` physics typing across LOGO groups, with no group dropping `> 0.05`, and explicit reporting of Ball & Cage recall.

---

### Step 5: Sequential Decision Layer & Run-to-Failure Validation (CPU, ~2 h)
**Goal:** Turn window scores into low-false-alarm operational alerts over days/months.

1. **Long-baseline CUSUM threshold:** Validate the Phase 3 lead (`notes/30`)—setting CUSUM threshold `h` from accumulated healthy history—across all run-to-failure dev sets (`xjtu_sy`, `paderborn_ldm`, `femto`, `unsw`).
2. **Operating-point conditioning:** Combine the learned/physics detector with the L0 ISO 20816 velocity-RMS level trigger and the WP30 abstain rule (flag "unseen operating condition" rather than false-alarming).

---

### Step 6: Freeze `v2.0` & Run the Sealed Final Exam (`WP35`) (GPU/CPU, ~1–2 h)
**Goal:** Unbiased, one-shot real-world proof.

1. **Freeze:** Record exact git SHA, cache fingerprints, model weights, and pre-registered exam protocol.
2. **Score ONCE on sealed sets:**
   - `wind_turbine` (2 MW real field turbine, 50 days, inner-race fault, 97.6 kHz)
   - `ims` (3 run-to-failure tests, real inner/roller/outer faults)
   - (`ferrara` / `kaist_rtf` if manually uploaded later)
3. **Report honestly:** Side-by-side table of LOGO dev vs sealed exam (AUC, lead time, false alarms/day, typing accuracy). Never tune on exam results.
4. **Owner Requirements Report (`WP36`):** Concrete spec for deploying on your real target machine (required sensor `fs`, number of healthy speeds & minutes needed, expected FA/day, abstain behavior, and "first real maintenance label" update path).

---

## 4. Locked Decisions (Confirmed 2026-12-17)

1. **Dataset bank:** Start immediately with the **33 complete datasets already on `/mnt/vault`** (no waiting for manual Mendeley uploads). Prune redundant trimmed sets (`dirg_hr`, `sdust_hr`, `saarland_hr`, `~4.6 GB`) only if/when vault space is needed for caches or checkpoints, since `*_hr_full` versions are already complete.
2. **Geometry modes:** Bearing geometry is usually known, so **both modes are first-class**:
   - **Geometry-known mode (primary):** Uses `BPFO, BPFI, BSF, FTF` relative-tolerance sub-bands (`±5%`) + harmonics `1..5` + sidebands for both detection and fault typing.
   - **Geometry-free mode (fallback):** Uses the 135 interpolated order bins (`0.5–20` orders) for machines/bearings where geometry is unavailable or uncertain.
