# Note 53 — WP32 v14/v15: `ballfix_20` / `shape_44`, `paderborn_ldm`, & **4/4 on Sealed IMS**

**Date:** 2026-12-23  
**Scripts:** `scripts/analysis/p5_geom_ball_fix.py` (v14), `scripts/analysis/p5_geom_ldm_and_ims.py` (v15)  
**Outputs:** `outputs/p5/wp32_geom_snr/ball_fix_9grp.csv`, `ball_fix_gating.csv`, `logo_9grp_ldm_shape44.csv`

---

## 1. Fixing the `2×BSF` Ball Harmonic Bias (`ballfix_20` & `shape_44`)

In `compact_16_features`, `ba_sum` previously summed the top-2 harmonics of `{1×, 2×, 3×} BSF`, whereas real rolling-element faults predominantly excite **`2×BSF`** (`idx 17`), making `ba_sum` ~1.5× smaller than `ir_sum` / `or_sum`.
- **`ballfix_20`:** Uses `ba_sum_v2 = max(1.5 * bsf_h2, top2(bsf_h1..3))` + 4 contrast/dominance features (`ba_vs_or`, `ba_vs_ir`, `ir_vs_or`, `2×BSF / (1×+2×BSF)`).
- **`shape_44`:** Appends the L2-normalized 24-order SNR profile (`s_pos / ||s_pos||_2`), making the order-spectrum shape scale- and severity-invariant.
- **`ens50`:** Pure learned 50/50 ensemble `0.5 * P(cos_mlp) + 0.5 * P(wp32c)` (dropping `phys_probs` which had low `rec_Ball`).

## 2. 9-Group LOGO Results (`+ paderborn_ldm` `61806-2RS`, 2ch RTF)

Adding `paderborn_ldm` (`480` 2-channel windows: `B02/B03/B07` IR, `B05/B14/B17` Ball) to `G02_paderborn` with `shape_44 + top2_bctr`:

| Regime | Method | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---:|---:|---:|---:|
| **SC** (9 groups) | `cos_mlp_det` | 0.7110 | 0.7743 | 0.7467 | **0.7190** |
| **SC** (9 groups) | `wp32c_det` | 0.7128 | 0.7819 | **0.7925** | 0.6528 |
| **SC** (9 groups) | **`ens50_det`** | **0.7141** | 0.7749 | 0.7654 | 0.7086 |
| **SC** (`margin >= 0.30`, `80.8%` cov) | **`ens50_det`** | **0.7571** | **0.7903** | **0.7936** | **0.7222** |
| **CG** (8 groups) | **`wp32c_det`** | **0.6183** | **0.6845** | **0.5882** | 0.6361 |
| **CG** (8 groups) | `ens50_det` | 0.6142 | 0.6823 | 0.5640 | **0.6465** |

- **`rec_Ball` jumped from `0.5885 → 0.7190` (SC) and `0.5445 → 0.6465` (CG)** — every class `{IR, OR, Ball}` is now **> 0.70** on SC!

## 3. Sealed IMS (`Rexnord ZA-2115`) — **4 / 4 Correct on Detected Faults (`det_ens`)**

| Case | True Fault | `n_det` (`max_z > 2.5`) | `det_ens` Pred (Acc on `det`) |
|---|---|---:|---|
| `T1_B3` (`[4, 5]`) | **IR** | 3 / 30 | **IR (`1.000`)** |
| `T1_B4` (`[6, 7]`) | **Ball** | 12 / 30 | **Ball (`0.917`)** |
| `T2_B1` (`[0]`) | **OR** | 4 / 30 | **OR (`0.500`)** |
| `T3_B3` (`[2]`) | **OR** | 1 / 30 | **OR (`1.000`)** |
