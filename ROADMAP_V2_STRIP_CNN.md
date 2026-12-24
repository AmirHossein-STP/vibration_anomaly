# Roadmap v2.0: Hybrid Detection + Geometry-Aligned Strip-CNN & Cross-Strip Attention

**Status:** Active  
**Baseline:** `checkpoint-p5-wp32-v17-sdust-fix` (`0.7382` SC / `0.7939` gated; `0.6673` CG / `0.7282` gated; `4/4` Sealed IMS `det_ens`)

---

## Step 1 — Ship the Frozen Hybrid Detection + Typing Pipeline (`v2.0`)
**Goal:** Combine our strongest zero-shot **detectors** with our strongest zero-shot **typer** into one tested, frozen `v2.0` baseline before starting new architecture research.

1. **Detection Gate (`HybridDetector`):**
   - Combine **Path 2 `RefConditionedConvNeXt`** (strong on low-SNR real damage like `ims` and `wind_turbine`, `0.832` sealed AUC) + **Path 1 `v1.2_topk5`** (fast geometry-free spectral-distance anomaly score) + **Order-Line `det_score` (`max_z > 2.5`)**.
   - Support an automatic **geometry-free fallback** when `bearing_geometry` is `None` (returns `anomaly_score`, `is_faulty`, and `"UnknownGeometry"`).
2. **Fault Typing Head (`ZeroShotFaultTyper`, WP32 v17):**
   - Route detected windows (`is_faulty == True` and `geom is not None`) into `ZeroShotFaultTyper` (`shape_44 + top2_bctr + ens50`) with confidence margin gating (`IR`, `OR`, `Ball`, or `Abstain`).
3. **Verification & Freeze:**
   - Package under `src/domain_adaptation/hybrid_pipeline.py` with unit tests in `tests/test_hybrid_pipeline.py`.
   - Benchmark on dev LOGO + Sealed IMS/Wind Turbine (when server is up) and tag `v2.0-hybrid-baseline`.

---

## Step 2 — Geometry-Aligned Strip-CNN + Cross-Strip Attention (`WP36`)
**Goal:** Replace hand-crushed `shape_44` (`±0.12` fixed window, collapsed bands) with a learned deep architecture that preserves **slip**, **sideband asymmetry**, and **all frequency bands up to 51.2+ kHz**, while keeping strict order alignment.

*(Requires GPU server via `./remote/box up <ip>`.)*

1. **4-Strip Extraction (`extract_4strips`):**
   - For each window & channel, compute whitened squared-envelope FFTs across `B` bands (`Full, 0.5–2k, 2–4k, 4–6.5k, 6.5–16k, 16–48k Hz` with a per-band validity mask for lower-rate sensors).
   - Extract **4 aligned 2D local order strips** centered on `[BPFO, BPFI, BSF, FTF]`:
     - Shape per strip: `(H=5 harmonics, W=33..41 order bins covering ±0.5 orders around each harmonic, B bands)` + healthy-baseline Z-score normalization + `top2` channel consensus + per-band centering.
     - Include **2×BSF** explicitly in the BSF strip (`0.5×, 1×, 2×, 3×, 4× BSF` or `1..5 × BSF`).
2. **Model Architecture (`StripCrossAttnNet`):**
   - **Shared Strip Encoder:** A single 2D ConvNeXt/ResNet block applied with **shared weights** to all 4 strips, learning one universal *"harmonic comb + sideband"* detector rather than 4 separate memorizations.
   - **Cross-Strip Attention:** Multi-head self-attention across the 4 strip tokens (`[tok_OR, tok_IR, tok_Ball, tok_Cage]`) so the network compares strips against each other (e.g., resolving `2×BSF` vs `BPFO` harmonic leakage).
   - **Training Tricks:** Coherent band-EQ randomization (simulates unseen housing resonances), Condition-Gap support sampling, and `BCE/CE + SupConLoss` + Cosine Prototype head (with Target-Adapted Prototypes).
3. **Adoption Gate:**
   - Must beat `WP32 v17` (`0.7382` SC / `0.6673` CG ungated, `0.7939` SC / `0.7282` CG gated) on the 11-group LOGO benchmark without tuning on sealed `ims` or `wind_turbine`.

---

## Step 3 — Close the 3 Remaining Practical Gaps
1. **Cage (`FTF`) + Combined Faults (Multi-Label Sigmoid):**
   - Replace 3-class `softmax` with 4-class **multi-label `sigmoid`** (`[IR, OR, Ball, Cage]`), enabling combined faults (`IR+OR`, `OR+Ball`, `IR+Ball+Cage`) using `paderborn_ldm` (`B01, B04, B06, B08..B16`), `arkansas` (`2,450` combo records), `upm_b_hr` (`OR+Ball`), and `xjtu_sy` (`Bearing1_5, Bearing3_2`).
2. **High-Rate Band Support (`> 25.6 kHz`):**
   - Extend envelope bands up to `48 kHz` with band-validity masking so `97.6 kHz` machines (`wind_turbine`) retain their high-frequency resonance bands.
3. **Automatic Geometry-Free Fallback:**
   - Seamlessly fall back to `RefConditionedConvNeXt` + `v1.2_topk5` detection when bearing geometry is unavailable.

---

## Step 4 — Real Target Machine Validation (When Available)
1. Run the frozen pipeline on healthy target recordings first: verify baseline calibration, multi-day drift, false-alarm rate, and speed-coverage abstention.
2. Log every alarm with maintenance outcomes so the first confirmed real fault can fine-tune target prototypes.
