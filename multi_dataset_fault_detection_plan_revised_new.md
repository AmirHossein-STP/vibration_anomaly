# Path 2 Plan: Data-Driven Cross-Machine Generalization for Zero-Shot Fault Diagnosis

**Created:** 2026-12-17  
**Track:** Path 2 — Generalization through **high-variety multi-dataset learning & deep architectures** (parallel to Path 1's signal-processing/physics-feature track).  
**Primary Objective:** **Zero-shot fault typing (diagnosis)** on an unseen target machine where we have **only healthy vibration data** (plus shaft speed, and usually bearing geometry, with a geometry-free fallback).  
**Target Fault Taxonomy (common across databases):** `Healthy (0)`, `Inner Race (1)`, `Outer Race (2)`, `Ball (3)`, `Cage (4)` (with `Combined` evaluated separately / mapped to multi-label or excluded from single-fault typing accuracy per protocol).  
**Active Server:** RTX 3090 (`95.156.252.155`, 24 GB VRAM, 8 CPU, 29 GB RAM, 73 GB free SSD, `/mnt/vault` with 33 complete datasets).

---

## 1. The Core Design Philosophy (Why Standard Deep Learning Fails & How We Solve It)

1. **Why naive `f(x) → fault_type` fails:** Even across ~13–15 distinct lab rigs, a standard classifier learns rig-specific structural resonances and sensor transfer paths. On an unseen machine, it collapses.
2. **Our unique advantage:** We *always* have **healthy data from the target machine**. Therefore, our models should **never** classify a query window in isolation. They should be **Reference-Conditioned (In-Context)**:
   $$\hat{y} = f_\theta\Big(x_{\text{query}} \;\Big|\; S_{\text{healthy}} = \{x^{(1)}_h, \dots, x^{(K)}_h\},\; m_{\text{speed}},\; m_{\text{geom}}\Big)$$
   By seeing `query` alongside `K` healthy windows from the *same* machine, the network learns end-to-end to **factor out the unseen machine's structural transfer path in latent space** and classify only the fault-induced change.
3. **Minimal-to-medium preprocessing (no heavy hand-crafted features):**
   - Standardize sampling (native rate up to `25.6 kHz` or `51.2 kHz`) and apply **light angular resampling** (fixed shaft revolutions per window, e.g., 20 revolutions) *or* feed standard **multi-resolution log-STFT / raw 1D waveform** with speed conditioning.
   - No hand-crafted CPW+SES order-bin peak pickers—let the neural network learn the representation from the high-variety data.
4. **Turning ~15 physical rigs into 10,000+ virtual rigs:**
   - **Coherent Episode Transfer-Path Randomization:** In each training episode, generate a random smooth FIR/EQ resonance filter $H_{\text{rand}}(f)$ and apply the **exact same filter** to both $x_{\text{query}}$ and all $K$ windows in $S_{\text{healthy}}$. This simulates thousands of unseen machine housings while preserving the true relationship between healthy and faulty signals on the same machine.
   - **Condition-Gap Episodic Training:** Pair $x_{\text{query}}$ from speed/load $c_1$ with $S_{\text{healthy}}$ from a *different* speed/load $c_2$ of the same rig, forcing the network to learn speed/load-invariant residual extraction.
   - **Source-Only Domain Invariance:** Apply rig-adversarial loss (or Group-DRO) on the *latent residual* across the **15 source rigs only** (never touching the healthy-only target), forcing the residual representation to be rig-agnostic.
   - **Geometry-Token Dropout (30%):** Bearing geometry (`BPFO, BPFI, BSF, FTF` ratios) is passed as conditioning metadata, but randomly masked out 30% of the time during training so a single model supports both **geometry-known (primary)** and **geometry-free (fallback)** targets.

---

## 2. Non-Negotiable Evaluation Rules

- **Leave-One-Group-Out (LOGO):** Hold out entire lab/rig families (`G01–G19+`, deduplicating any CWRU copies inside `seu`). A model is judged strictly on machines/labs it has **never seen**.
- **Zero target fault leakage:** No hyperparameter, checkpoint, or threshold is ever chosen using target fault labels.
- **Two regimes per held-out unit:**
  - **SC (Same-Condition):** Healthy support $S_{\text{healthy}}$ from the same speed/load as $x_{\text{query}}$.
  - **CG (Condition-Gap):** Healthy support $S_{\text{healthy}}$ from a different speed/load than $x_{\text{query}}$.
- **Metrics:**
  - **Primary (Fault Typing):** Macro-averaged **balanced accuracy** over the fault classes present in the held-out group, plus **per-class recall** (`IR, OR, Ball, Cage` reported separately) and confusion matrix.
  - **Secondary (Healthy vs Faulty):** Window & recording AUC, worst-unit false-alarm rate at cross-fitted conformal threshold (`α = 0.10`).
- **Replication:** 5 seeds (`0–4`), mean ± sd, last-epoch weights.
- **Sealed Exam (`WP35`):** `wind_turbine` (2 MW real field turbine) and `ims` stay completely untouched until final freeze.

---

## 3. Candidate Architectures Designed for Cross-Machine Generalization

All three architectures share the same **episodic data loader**, **coherent transfer-path augmentation**, and **LOGO evaluation harness**, allowing a fair head-to-head comparison on the RTX 3090.

### Architecture 1: Reference-Conditioned Multi-Scale 1D/2D ConvNeXt (Baseline Deep Model)
*Fast, strong local inductive bias, ~3–5M parameters.*
- **Input:** Multi-resolution log-STFT (e.g., short window for sharp impacts + long window for harmonic resolution) of $x_{\text{query}}$ and $K=8$ healthy support windows $S_{\text{healthy}}$ (angular-resampled to fixed revolutions so fault harmonics align across speeds).
- **Shared Encoder:** 2D ConvNeXt / ResNet backbone produces feature maps $F_q$ and $\{F_h^{(k)}\}_{k=1}^K$.
- **Latent Subtraction & Normalization:**
  - Compute support mean $\mu_S$ and std $\sigma_S$ across the $K$ healthy windows.
  - Form the **learned latent residual**: $R = [F_q - \mu_S,\; (F_q - \mu_S) / (\sigma_S + \epsilon),\; F_q \odot \mu_S]$.
- **Metadata Conditioning:** FiLM layers (scale & shift) conditioned on `(shaft_speed, geometry_ratios, geometry_mask)`.
- **Heads:**
  - 5-class fault typing head (`Healthy, IR, OR, Ball, Cage`) + auxiliary source-rig discriminator (with Gradient Reversal Layer) on $R$ to strip rig identity.

### Architecture 2: In-Context Cross-Attention Vibration Transformer (Primary Generalizer)
*Explicitly designed to "compare" query against unseen machine's healthy support, ~8–15M parameters.*
- **Input:** Patchified log-STFT (or 1D waveform patches) of $x_{\text{query}}$ and $K=8$ healthy support windows $S_{\text{healthy}}$.
- **Metadata Tokens:** Learnable tokens encoding `(shaft_speed_query, shaft_speed_support, BPFO, BPFI, BSF, FTF)` (with 30% geometry-token dropout).
- **Transformer Blocks (alternating):**
  1. **Self-Attention** over query tokens + metadata tokens (captures periodic harmonic combs and sidebands across time/frequency).
  2. **Cross-Attention** where query tokens attend to the $K$ healthy support tokens (learns to dynamically cancel background resonances, gearmesh, and speed-shifted normal harmonics—even under condition gap).
- **Metric / Prototype Output Head:**
  - Produces a normalized fault embedding $z_q$ trained with **Supervised Contrastive Loss (SupCon)** + **ArcFace / Cosine Classification** across all source rigs, so `IR` on Rig A clusters with `IR` on Rig B regardless of machine.

### Architecture 3: Self-Supervised Multi-Dataset Foundation Pretraining (Vib-MAE) + Reference-Conditioned Fine-Tuning
*Tests whether pretraining on all unlabeled vibration data (including run-to-failure sets) unlocks stronger generalization, ~15–25M parameters.*
- **Stage 1 (Self-Supervised Pretraining):** Masked Autoencoder (MAE, 75% patch masking) trained on **every window** across all 15+ datasets—including unlabeled/run-to-failure data (`paderborn_ldm`, `xjtu_sy`, `femto`, `unsw`, `dirg_hr_full`, `sdust_hr_full`, `saarland_hr_full`, `nln_emp`, `arkansas`, etc.).
- **Stage 2 (Reference-Conditioned Fine-Tuning):** Attach the Cross-Attention support-comparison layers (from Arch 2) and fine-tune episodically on labeled source groups for 5-class fault typing.

---

## 4. Step-by-Step Execution Plan

### Step 0: Lightweight Path 2 Episodic Loader (Builds on Completed Bank Consolidation, CPU, ~1 h)
*Prerequisite (already completing in parallel):* Reuse the unified dataset loaders, verified bearing geometry metadata, common fault-label mapping (`Healthy, IR, OR, Ball, Cage, Combined`), `seu`/`cwru` deduplication, and LOGO group splits already built during vault/bank consolidation. Do **not** rebuild them. (The resulting `p5bank-v1` physics cache also serves as the exact Path 1 benchmark on identical LOGO folds.)

1. **Build fast PyTorch episodic dataset on top of the existing unified loaders:**
   - Pre-extract/cache **multi-resolution log-STFTs** (minimal preprocessing: native rate capped at `25.6 kHz`, optional light angular resampling to fixed revolutions; no CPW/SES/order-bin engineering) onto the fast 73 GB SSD for high-throughput GPU training.
   - Implement the **Episodic Sampler**: each batch samples `(rig, query_window, K=8 healthy_support_windows, speed, geometry, label)` with configurable SC vs CG support sampling.
2. **Gate 0:** Verify zero cross-group leakage, balanced rig sampling (so huge datasets like `saarland_hr_full` don't drown out smaller ones like `mfpt` or `jnu`), and data loader throughput >500 episodes/sec on the RTX 3090.

### Step 1: Data-Driven Augmentation & Sanity Benchmark (RTX 3090, ~2–3 h)
1. Implement **Coherent Episode Transfer-Path Randomization** (random FIR/EQ filter applied identically to query + support), random SNR/AWGN injection, speed-jitter, and **Geometry-Token Dropout (30%)**.
2. Run a quick **Naive Classifier Control** (standard 2D ConvNeXt *without* healthy support conditioning) on LOGO to establish the exact failure baseline on our 15-rig bank.
3. **Gate 1:** Confirm the pipeline runs cleanly end-to-end on the RTX 3090 and log the naive baseline's LOGO typing accuracy.

### Step 2: Train & Evaluate Architecture 1 (Reference-Conditioned ConvNeXt, RTX 3090, ~4–6 h)
1. Train Arch 1 across LOGO folds (5 seeds) with:
   - Coherent transfer-path randomization
   - Condition-gap episodic sampling
   - Source-only rig-adversarial loss on the latent residual
2. Run key ablations (one change at a time):
   - With vs without healthy support $S_{\text{healthy}}$
   - With vs without coherent transfer-path randomization
   - Geometry-known vs geometry-free evaluation (using the same trained model)
3. **Gate 2:** Measure LOGO typing balanced accuracy (SC and CG) and per-class recall (`IR, OR, Ball, Cage`) vs Naive Control and Path 1's physics typing baseline (`v1.1`).

### Step 3: Train & Evaluate Architecture 2 (In-Context Cross-Attention Transformer, RTX 3090, ~6–10 h)
1. Train Arch 2 across LOGO folds (5 seeds) with SupCon + Cosine classification head.
2. **Data-Diversity Scaling Curve:** Train Arch 2 on `3 → 6 → 10 → All` source rig groups to directly measure whether generalization is still climbing with dataset variety.
3. **Gate 3:** Compare Arch 2 vs Arch 1 on LOGO typing balanced accuracy, CG robustness, and Ball/Cage recall.

### Step 4: (Conditional) Architecture 3 — Self-Supervised Vib-MAE Pretraining (RTX 3090, ~10–15 h)
- **Trigger:** Run if Step 3's scaling curve shows performance is still growing with data diversity (indicating data-limited representations).
- Pretrain Vib-MAE on all windows across all dev datasets (including unlabeled run-to-failure trajectories), then fine-tune with the winning reference-conditioned head from Step 2/3.
- **Gate 4:** Must beat the scratch-trained winner on LOGO typing balanced accuracy by ≥ `+0.02` to justify the added complexity.

### Step 5: Freeze Best Path 2 Model & Run Sealed Final Exam (`WP35`, ~1–2 h)
1. Freeze the winning architecture, weights, and exact git SHA.
2. Score **once** on the sealed real-world sets (`wind_turbine`, `ims`), comparing Path 2 (data-driven generalization) directly against Path 1 (signal-processing generalization).
3. Document an honest verdict: where Path 2 wins, where Path 1 wins, and whether combining them (ensemble) is warranted for deployment.
