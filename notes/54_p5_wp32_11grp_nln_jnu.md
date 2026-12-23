# Note 54 — WP32 v16: 11-Group LOGO (`+ G17_nln_emp` 5ch & `G16_jnu`) + Sealed IMS

**Date:** 2026-12-23  
**Script:** `scripts/analysis/p5_geom_11grp_nln_jnu.py`  
**Catalog additions (`src/domain_adaptation/bearings.py`):**
- `SKF 6308/6309 (NLN)`: `Z=8, d=15.08, D=64.2` (verified `BPFO=3.06, BPFI=4.94` on `nln_emp`)
- `JNU NU205`: `Z=13, d=7.0, D=38.5` (verified `BPFO=5.40, BPFI=7.77` at `1.013×` nominal rpm on `jnu_hr`)  
**Outputs:** `outputs/p5/wp32_geom_snr/logo_11grp_shape44.csv`

---

## 1. Extracted Caches
- **`nln_emp` (`G17_nln_emp`, 5 channels, `5.2G`):** `2,228` windows (`Healthy=960, OR=588, IR=500, Ball=180`), excluding `label=4` non-bearing faults (`unbalance`, `broken rotor bar`, `impeller`, `soft foot`, etc.).
- **`jnu_hr` (`G16_jnu`, 1 channel):** `120` windows (`Healthy=30, IR=30, OR=30, Ball=30`).

## 2. 11-Group LOGO Summary (`shape_44 + top2_bctr`)

| Regime | Method | `fault_bacc` | `rec_IR` | `rec_OR` | `rec_Ball` |
|---|---|---:|---:|---:|---:|
| **CG** (9 groups) | `cos_mlp_det` | 0.6281 | 0.6760 | 0.5959 | **0.6715** |
| **CG** (9 groups) | **`wp32c_det`** | **0.6307** | **0.6780** | **0.6120** | 0.6595 |
| **CG** (`margin >= 0.45`, `75.5%` cov) | **`ens50_det`** | **0.6855** | 0.6697 | 0.6477 | **0.8059** |
| **SC** (10 groups) | **`cos_mlp_det`** | **0.7047** | 0.7560 | 0.8041 | **0.6314** |
| **SC** (`margin >= 0.45`, `69.1%` cov) | **`ens50_det`** | **0.7593** | **0.7617** | **0.8170** | **0.7168** |

### Highlights on Unseen Rigs
- **`G17_nln_emp` (Navy e-motor pump rig, 740/1110/1480 rpm):** **`0.8917`** CG `fault_bacc` across all 3 methods (`cos_mlp`, `wp32c`, `ens50`).
- **`G18_upm` (`FAG 22205E1KC3`):** **`0.9716`** SC (`cos_mlp`, `ens50`).
- **`G02_paderborn` (`6203` + `61806-2RS`):** **`0.9502`** SC (`wp32c`), **`0.7910`** CG (`cos_mlp`).
- **`G05_mfpt`:** **`1.0000`** SC, **`0.9559`** CG.
- **`G12_saarland`:** **`0.9681`** SC.

## 3. Sealed IMS (`Rexnord ZA-2115`) — **4 / 4 Correct on Detected Windows (`det_ens`)**
- `T1_B3` (IR): **`IR (1.000)`** (`n_det=3/30`)
- `T1_B4` (Ball): **`Ball (0.917)`** (`n_det=12/30`)
- `T2_B1` (OR): **`OR (0.500)`** (`n_det=4/30`)
- `T3_B3` (OR): **`OR (1.000)`** (`n_det=1/30`)
