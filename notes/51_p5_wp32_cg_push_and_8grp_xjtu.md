# Note 51 — WP32 v11/v12: `top2` Channel Consensus, Per-Band Order Centering, Confidence Gating, & 8-Group LOGO (`+ G07_xjtu`)

**Date:** 2026-12-23  
**Scripts:** `scripts/analysis/p5_geom_cg_push.py` (v11), `scripts/analysis/p5_geom_8grp_xjtu.py` (v12)  
**Outputs:** `outputs/p5/wp32_geom_snr/cg_push_ablation.csv`, `cg_push_gating.csv`, `logo_8grp_xjtu.csv`, `logo_8grp_gating.csv`

---

## 1. WP32 v11 — Channel Consensus & Per-Band Order Centering (7 LOGO Groups)

In `p5_geom_cg_push.py` (run `20261223-095007_p5_geom_cg_push_v5`), we tested two physics-motivated fixes for **Condition-Gap (CG)** shifts:
1. **`top2` channel consensus (`np.partition(z_ch, -2, axis=1)[:, -2]`):** On 3–6 channel rigs (`dirg_hr_full`, `sdust_hr_full`, `saarland_hr_full`), a localized bearing fault often excites 2 sensors strongly while leaving distant sensors quiet; `top2` captures the fault without being diluted by `median` or fooled by 1 noisy sensor.
2. **Per-band order centering (`bctr`):** Subtracting the per-window, per-band median across the 24 masked-SNR orders removes broadband speed-induced noise-floor jumps between the low-speed healthy baseline and higher-speed test conditions.

| Regime | Variant | `phys_det` | `cos_mlp3_det` | `wp32c_det` | `hybrid_det` | `cos_mlp3_rec` | `wp32c_rec` |
|---|---|---:|---:|---:|---:|---:|---:|
| **CG** | `median_raw` (v10) | 0.5167 | 0.5538 | 0.5502 | 0.5561 | 0.5592 | 0.5611 |
| **CG** | `median_bctr` | 0.4976 | 0.5534 | 0.5529 | 0.5463 | 0.5487 | 0.5599 |
| **CG** | `top2_raw` | 0.5557 | 0.5552 | 0.5464 | 0.5804 | 0.5443 | 0.5384 |
| **CG** | **`top2_bctr`** | 0.5256 | **0.5850** | **0.6007** | 0.5678 | 0.5512 | **0.5688** |
| **SC** | `median_raw` (v10) | 0.6188 | 0.6870 | 0.6909 | 0.6518 | 0.6637 | 0.6621 |
| **SC** | **`top2_bctr`** | 0.6298 | **0.6916** | 0.6834 | 0.6570 | 0.6682 | 0.6669 |

- Combining `top2` + `bctr` is strongly synergistic on **CG**: `wp32c_det` jumps **`+0.0505`** (`0.5502 → 0.6007`) and `cos_mlp3_det` jumps **`+0.0312`** (`0.5538 → 0.5850`).

---

## 2. WP32 v12 — Adding 8th LOGO Group (`G07_xjtu`, `LDK UER204`, 2ch RTF)

In `p5_geom_8grp_xjtu.py` (run `20261223-095526_p5_geom_8grp_xjtu_v2`), we extracted 2-channel masked local SNR features (`758` windows: first 15% healthy, last 15% faulty) for the 13 single-fault `xjtu_sy` bearings (`IR=120, OR=203, Cage=59, Healthy=376`):

| Regime | Variant | `phys_det` | `cos_mlp3_det` | `wp32c_det` | `hybrid_det` |
|---|---|---:|---:|---:|---:|
| **CG** (7 groups) | `median_raw` | 0.5332 | 0.5835 | 0.5884 | 0.5678 |
| **CG** (7 groups) | **`top2_bctr`** | 0.5379 | **0.6078** | **0.6138** | 0.5770 |
| **SC** (8 groups) | `median_raw` | 0.6205 | 0.6739 | 0.6798 | 0.6464 |
| **SC** (8 groups) | `top2_bctr` | 0.6275 | 0.6615 | 0.6672 | 0.6436 |

- On unseen **`G07_xjtu` (`LDK UER204`)**, `hybrid_det` reaches `0.6147` CG / `0.5880` SC and `wp32c_det` reaches `0.6118` CG even though `CosineMLP3`/`wp32c` only predict `{IR, OR, Ball}` (so `Cage=4` in `xjtu_sy` has `0.00` recall, meaning `{IR, OR}` recall on `G07_xjtu` is `~0.92`).

---

## 3. Confidence Margin Gating (`p_top1 - p_top2`, 8-Group `top2_bctr`)

| Regime | Method | `margin >= 0.00` (`cov=100%`) | `margin >= 0.15` | `margin >= 0.30` | `margin >= 0.45` |
|---|---|---:|---:|---:|---:|
| **CG** | `cos_mlp3` | 0.6078 | 0.6234 (`cov=87.8%`) | 0.6153 (`cov=76.5%`) | 0.6255 (`cov=64.3%`) |
| **CG** | `wp32c` | **0.6138** | **0.6281** (`cov=81.5%`) | 0.5784 (`cov=62.0%`) | 0.6050 (`cov=40.8%`) |
| **CG** | `hybrid` | 0.5770 | 0.5835 (`cov=91.3%`) | 0.6130 (`cov=81.0%`) | **0.6305** (`cov=70.1%`) |
| **SC** | `hybrid` | 0.6436 | 0.6549 (`cov=92.1%`) | 0.6769 (`cov=84.2%`) | **0.7227** (`cov=75.8%`) |
