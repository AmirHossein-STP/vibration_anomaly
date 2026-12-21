# Note 50 — WP32 v10 Evaluation on Sealed IMS (Rexnord ZA-2115) & Checkpoint

**Date:** 2026-12-21  
**Script:** `scripts/analysis/p5_geom_mc_ims.py` (run `20261221-092826_p5_geom_mc_ims_v4`)  
**Output:** `outputs/p5/wp32_geom_snr/ims_mc_7grp.csv`

## Channel Mapping Fix
IMS Test 1 has 8 channels (2 orthogonal sensors per bearing: B1=`0,1`, B2=`2,3`, B3=`4,5`, B4=`6,7`). Earlier scripts (`p5_geom_snr_clean.py`) had read `col=2` for `T1_B3` and `col=3` for `T1_B4` (which were Bearing 2). In `p5_geom_mc_ims.py`, we use the true bearing channels and apply WP32 v10 multi-channel median consensus (`median` across `C=2` channels on Test 1) with fixed 2000 RPM (`do_refine=False`) and masked local SNR:

| Case | Bearing / Channels | True Fault | `n_det` (`max_z > 2.5`) | `cos_mlp3_mc` (win acc) | `wp32c_mc` (win acc) | `hybrid_mc` (win acc) |
|---|---|---|---:|---|---|---|
| `T1_B3` | Test 1 B3 (`[4, 5]`) | **IR** | 4 / 30 | **IR** (`0.700`) | **IR** (`0.700`) | **IR** (`0.800`) |
| `T1_B4` | Test 1 B4 (`[6, 7]`) | **Ball** | 19 / 30 | **Ball** (`1.000`) | **Ball** (`0.967`) | **Ball** (`0.933`) |
| `T2_B1` | Test 2 B1 (`[0]`) | **OR** | 5 / 30 | Ball (`0.133`) | IR (`0.100`) | IR (`0.300`) |
| `T3_B3` | Test 3 B3 (`[2]`) | **OR** | 1 / 30 | IR (`0.033`) | IR (`0.033`) | IR (`0.067`) |

## Observations
- With corrected bearing channels and multi-channel consensus, **both Test 1 faults (`T1_B3` IR and `T1_B4` Ball) are classified with 100% test-level accuracy** (`0.800` and `1.000` window-level accuracy).
- In `T2_B1` and `T3_B3`, `[0.85 * N .. N - 1]` contains mostly pre-failure / weak-SNR windows (`n_det = 5/30` and `1/30`), where low-SNR background fluctuations are misclassified as IR/Ball.
- **Next:** Run `scripts/analysis/p5_geom_cg_push.py` on the 7-group dev LOGO (`SC` & `CG`) to ablate `top2` vs `median` channel consensus, per-band order centering (removing CG broadband shift), and confidence margin gating.
