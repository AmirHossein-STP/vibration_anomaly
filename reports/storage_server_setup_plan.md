# Storage Server Sizing, Setup, and Phase 5 Restart Plan

**Date:** 2026-12-09 *(updated 2026-12-10 with execution status)*  
**Branch / Commit at Investigation:** `phase4-data-bank`  
**Status 2026-12-10:** **120 GB vault initialized and populated** (`~23 GB` used, `~96 GB` free).
- **24 datasets complete on vault:** `cwru`, `mfpt`, `paderborn` (with `KA08.npz` merged), `xjtu_sy`, `paderborn_ldm`, `ims` (`SEALED`, fetched over OpenVPN), plus all 9 non-Mendeley `p4bank-1` & `*_hr` native sets (`jnu`, `dirg`, `sqv`, `upm_a/b/c`, `mafaulda`, `sdust`, `saarland`).
- **Blocked upstream (require browser download + `remote/box data push`):** Mendeley (`cf-mitigated: challenge` on `hust`, `ottawa_2018`, `ottawa_2023`, `dlr`/`dlr_hr`, `pla`, `uos_a/b/c`, `ferrara`, `kaist_rtf`) and NASA S3 (`403` on `femto`).
- **Preliminary WP31a/c run** completed on the 9/12 available sets (`outputs/p5/wp31/`), `outputs/p5/cache_band/` (`1.1 GB`) saved on vault, and `remote/box` updated to exclude `cache/`, `cache2/`, `cache_band/` on `box pull`. Compute box unmounted cleanly via `remote/box down`.

**Purpose:** Determine the exact persistent storage volume ("vault") to rent after the 32 GiB vault expired, identify which 32 GiB workarounds are no longer needed, and provide a step-by-step plan to rebuild the storage server and resume Phase 5 development (`WP30`–`WP36`).

---

## 1. Recommended Storage Volume to Rent

**Primary Recommendation: Rent `120 GB` (or `100 GiB` if you want zero changes to `mount_vault.sh` initially, though raising its cap is a 1-line edit).**

If you want to keep **every raw publisher archive** (`.rar`/`.zip`/`.mat`, ~166 GB) permanently on the vault in addition to the condensed banks, rent **`260 GB`** instead. For normal R&D, **`120 GB` is the sweet spot** because the codebase reads the condensed `p4bank-1` / `p4bank-2` / `prepared_pu` stores at runtime, and all raw files are already SHA-256-indexed in `remote/datasets/manifests/*.json`.

### Comparison of Volume Options

| Tier | Volume to Rent | What Fits | Pros & Cons |
|---|---|---|---|
| **Minimum (Lean Phase 5)** | **64 GiB** | Existing 24 datasets (`20.42 GB`) + 10 `*_hr` sets (`6.90 GB`) + `outputs/` & WP33 checkpoints (`~15 GB`) + small WP34 additions (`~5–8 GB`) | Leaves `ferrara` + `kaist_rtf` (`16.37 GB`) un-downloaded (`stage: pin`); tight if adding Tier 2 sets (`arkansas`, `unsw`, etc.) |
| **Recommended (Complete Phase 5 + Sealed Exam + Headroom)** | **120 GB** *(~112 GiB)* | Everything above **plus** `ferrara` + `kaist_rtf` kept sealed on vault (`16.37 GB`), WP34/35 datasets (`unsw`, `hust_hz`, `sca`, `wind_turbine`, Tier 2 `~12–15 GB`), full `cache_band/` + WP33 `.pt` checkpoints (`~15–20 GB`), and ~15–20 GB free headroom | Eliminates publisher-outage risk on the sealed Phase 3 exam; room for all of Phase 5 (`WP30`–`WP36`) without pruning caches; **requires 1-line edit to `remote/server/mount_vault.sh` (>100 GiB)** |
| **Full Raw Archive (Zero Condensation Deletion)** | **260 GB** *(~242 GiB)* | Everything in the 120 GB tier **plus** keeping all `166.06 GB` of raw archives (`paderborn_ldm` 50.2 GB, `saarland` 38.8 GB, `sdust` 19.2 GB, `uos` 11.2 GB, etc.) | Total independence from upstream hosts (Zenodo/Mendeley/MediaFire), at ~2.2× monthly storage cost with no runtime benefit |

### Detailed Storage Budget (`120 GB` Recommended Tier)

All sizes for manifested datasets are measured directly from `remote/datasets/manifests/*.json` (26 datasets):

| Category | Items | Exact / Expected Size |
|---|---|---|
| **1. Tier 0 raw datasets (`stage: vault`, 7 sets)** | `cwru` (0.66), `femto` (1.16), `hust` (0.70), `ims` (1.06), `mfpt` (0.04), `ottawa_2018` (0.80), `ottawa_2023` (0.30) | **4.72 GB** |
| **2. Condensed dev & run-to-failure sets (`stage: ssd`/`stream`, 17 sets)** | `paderborn` v1+v2 (1.78), `xjtu_sy` (2.42), `paderborn_ldm` (7.37), and 14 `p4bank-1` 12 kHz sets (`dirg`, `dlr`, `jnu`, `mafaulda`, `pla`, `saarland`, `sdust`, `sqv`, `uos_a/b/c`, `upm_a/b/c` = 4.13) | **15.69 GB** |
| **3. WP31 native-rate bank (`*_hr`, 10 sets in `registry.yaml`)** | `jnu_hr` (0.10), `dlr_hr` (0.10), `dirg_hr` (0.30), `sqv_hr` (0.10), `upm_a_hr` (0.15), `upm_b_hr` (0.25), `upm_c_hr` (0.10), `mafaulda_hr` (1.20), `sdust_hr` (1.70), `saarland_hr` (2.90) | **6.90 GB** |
| **4. Sealed Phase 3 exam kept on vault (`ferrara` + `kaist_rtf`)** | `ferrara` (12.05 GB, 2 Mendeley records) + `kaist_rtf` (4.33 GB, 1 Mendeley record) | **16.37 GB** |
| **5. WP34 & WP35 expansion datasets** | `unsw`, `hust_hz`, `nln_emp` (if reachable), field-realism sets (`sca`, `wind_turbine`), plus selected Tier 2 sets (e.g., `vibrobox`, `mcc5_thu`, `dirg` EnduranceTest 1.5 GB) | **12–15 GB** |
| **6. Outputs, caches, checkpoints, & environment** | `outputs/` mirror (currently 3.9 GB on Mac), WP31 `cache_band/`, WP32 residual library, WP33 PyTorch `.pt` checkpoints & tensors, `runs/` logs, `/mnt/vault/env/` (`uv`, `uv-cache`, `apt-debs`) | **15–20 GB** |
| **7. Reserves & filesystem overhead** | `fetch.py` `RESERVE_BYTES` (1 GB), `ext4` (`-m 0`) metadata (~2%), and 15–20% working headroom | **15–20 GB** |
| **Total Required** | | **86–98 GB → Rent `120 GB`** |

---

## 2. Investigation Findings: Current State & What Changes Now

### 2.1 What Survived Locally vs. What Expired
- **Intact on the local Mac:**
  - Full Git repository on `phase4-data-bank` (plus uncommitted `Nov 26` WP30 addendum edits).
  - `outputs/` (3.9 GB), including `outputs/p4/cache/` (134 MB), `outputs/p4/cache2/` (75 MB — all 18 caches SHA-256 verified by `p5_coverage.py --check-baseline`), `outputs/p3/` (20 MB), and 83 `outputs/remote_runs/` logs.
  - `data/raw/` (179 MB: 64 CWRU DE12 `.npz` files).
  - `data/pu/prepared_pu/` (437 MB) — **critically includes `KA08.npz` (13 MB)**, which is missing from Zenodo record `15845309`.
  - `remote/datasets/manifests/*.json` (26 SHA-256 manifests for integrity verification).
- **Lost with the expired 32 GiB vault (must be rebuilt):**
  - `/mnt/vault/datasets/` (~20.42 GB of downloaded/condensed datasets).
  - `/mnt/vault/env/` (~0.4 GB: `uv` binary, `uv-cache/`, `apt-debs/`).
  - Any remote-only `.pt`/`.npz`/`.npy` binaries not pulled with `remote/box pull --all`.

### 2.2 Technical Traps & 32 GiB Constraints Found in the Codebase
1. **Hardcoded `20–100 GiB` safety guard in `remote/server/mount_vault.sh` (line 33):**
   ```bash
   if [ "$size" -lt $((20 * 1024**3)) ] || [ "$size" -gt $((100 * 1024**3)) ]; then echo "size $((size / 1024**3)) GiB outside 20-100"; return; fi
   ```
   If you rent >100 GiB (e.g., `120 GB`), `remote/box up <ip> --init-vault` will **refuse to format the disk** until the upper bound is raised (e.g., to `500 * 1024**3`).
2. **Ephemeral Compute SSD is STILL ~76 GB free (100 GB total):**
   Even with a large monthly vault, the hourly compute box's root SSD (`~/work/scratch`) only has ~76 GB free (`remote/README.md`). Therefore:
   - Keep `paderborn_ldm` (`50.18 GB` raw) as `stage: stream` (one bearing ~3 GB at a time).
   - Fetch large `stage: ssd` sets (`saarland` `38.84 GB` raw, `sdust` `19.20 GB` raw) one at a time, or use `fetch.py`'s built-in scratch cleanup.
3. **Avoid double-downloading `74.8 GB` for `p4bank-1` + `*_hr` (`p4bank-2`):**
   The 10 `*_hr` entries in `remote/datasets/registry.yaml` pull the **exact same raw files** (`saarland` 38.84 GB, `sdust` 19.20 GB, `mafaulda` 7.38 GB, `sqv` 1.92 GB, `upm_a/b/c` 3.52 GB, `dirg` 1.65 GB, `dlr` 0.16 GB, `jnu` 0.08 GB) as their 12 kHz twins. Using `--keep-raw` on the first fetch and symlinking the raw directory to the `_hr` scratch path (or running both condensers against the same downloaded raw files) cuts download time and bandwidth in half.
4. **Keep `p4bank-1` parity intact; relax truncation only in new/v2 stores if desired:**
   - `remote/datasets/condense_saarland.py` trims recordings to 2 axes (`ai0`, `ai2`) and the first `30 s` of `60 s` `"to fit the vault"`. Do **not** overwrite `saarland` (`p4bank-1`) with 60 s data, or you will break `outputs/p4/cache2/` SHA-256 parity (`scripts/analysis/p5_wp30_caches.json`). If you later want full 60 s / 3-axis data for WP31+, create a new version key (e.g., `saarland_hr_full`).
5. **Now-unnecessary compromises you CAN drop with `120 GB`:**
   - **`ferrara` (12.05 GB) + `kaist_rtf` (4.33 GB):** Change from `stage: pin` to `stage: vault` (`role: sealed` stays!) so the sealed Phase 3 exam sits safely checksummed and read-only on your vault rather than relying on Mendeley staying unchanged until WP35.
   - **Aggressive `outputs/` / checkpoint pruning:** You no longer need to delete old feature caches or WP33 `.pt` checkpoints to stay under 32 GiB.
   - **DIRG `EnduranceTest.zip` (1.5 GB) & Saarland full duration:** Can be added cleanly in WP34 without squeezing existing sets.

---

## 3. Step-by-Step Implementation Plan

### Phase A — Pre-Rental Preparation on the Local Mac (0 compute cost)

1. **Verify local tests and commit current WP30 addendum work on `phase4-data-bank`:**
   ```bash
   .venv/bin/pytest -q -k "not slow"
   git status
   git add MASTER_PLAN.md notes/38_p4_v111_and_two_speed.md notes/39_p5_wp30_healthy_data_requirement.md \
     scripts/analysis/p4_baselines.py scripts/analysis/p5_coverage.py tests/test_p5_coverage.py \
     scripts/analysis/p5_wp30_caches.json
   git commit -m "WP30 comparison addendum and cache checksum verification"
   ```
2. **Raise the vault size guard in `remote/server/mount_vault.sh`:**
   - Edit line 33 of `remote/server/mount_vault.sh` so disks up to `500 GiB` are accepted:
     - Change `100 * 1024**3` → `500 * 1024**3` (and update the message `outside 20-100` → `outside 20-500`), and update the doc note in `remote/README.md`.
   - Commit this change before running `remote/box up`.
3. **(Optional, recommended for `120 GB`) Switch `ferrara` and `kaist_rtf` from `stage: pin` to `stage: vault`:**
   - In `remote/datasets/registry.yaml`, update `ferrara` (`expected_gb: 12.1`, `stage: vault`) and `kaist_rtf` (`expected_gb: 4.4`, `stage: vault`), keeping `role: sealed`.
   - Note: `ferrara` uses `pin_extra` for its second Mendeley record (`zz8hpyx939`); if switching to `stage: vault`, split into `ferrara_p1` / `ferrara_p2` or check `fetch.py` lines 450–454 (which currently only loops `pin_extra` when `stage == "pin"`). Alternatively, keep `stage: pin` in `registry.yaml` and simply `unseal` only at WP35 — or add a 3-line `extra_sources` loop in `fetch.py`.
4. **Verify `data/pu/prepared_pu/KA08.npz` exists locally** (confirmed present at `13 MB`) so it can be merged onto the vault in Phase C.

---

### Phase B — Rent the Storage Server & First Compute Box (CPU-Only Box)

> **Cost optimization:** Downloading and condensing ~180 GB of raw datasets is network- and CPU-bound, not GPU-bound. Rent a **CPU-only instance** (8+ cores, ~100 GB SSD, Ubuntu 22.04) with your new `120 GB` monthly storage volume attached, rather than paying hourly RTX 3090 rates during data ingestion.

1. **In the provider panel:**
   - Rent the **120 GB permanent monthly storage volume** (blank, unformatted).
   - Rent an **hourly CPU compute box** (Ubuntu 22.04, ≥8 cores, 100 GB SSD), attach the new 120 GB storage volume to it, and record `<IP>`.
   - Ensure your Mac's `~/.ssh/id_ed25519.pub` is installed on the rental.
2. **Initialize the vault and bootstrap the box (takes ~30–60 s):**
   ```bash
   remote/box up <IP> --init-vault
   ```
   What this does automatically:
   - Pushes the repo to `~/work/vibration_anomaly_detection`
   - Partitions & formats the blank `120 GB` block device as `ext4` (`-m 0`, label `vault`) and mounts it at `/mnt/vault`
   - Installs `unrar` and `p7zip-full` (caching `.deb`s on `/mnt/vault/env/apt-debs/`)
   - Downloads `uv 0.5.11` onto `/mnt/vault/env/bin/uv` and builds `~/work/venv` with `--system-site-packages`
   - Starts `syncd.sh` (60 s SSD → vault mirror)
3. **Verify the vault mount and free space:**
   ```bash
   remote/box status
   remote/box data list
   ```
   Confirm `/mnt/vault` reports `~110–118 GB free`.

---

### Phase C — Populate, Merge, and Verify All Datasets on the New Vault

Run these in detached `box` jobs (`remote/box logs last -f` to monitor; safe across SSH drops):

1. **Wave 1 — Tier 0 + `paderborn` + `xjtu_sy` + `paderborn_ldm` (~11.6 GB on vault, ~1–2 h):**
   ```bash
   remote/box data fetch cwru hust mfpt ottawa_2018 ottawa_2023 femto ims paderborn xjtu_sy paderborn_ldm
   remote/box logs last -f
   ```
   - `paderborn_ldm` streams 1 bearing (~3 GB) at a time from Hugging Face, condenses to 12 kHz (`7.37 GB`), and cleans up SSD scratch automatically.
2. **Merge missing Paderborn `KA08` from the Mac (`13 MB`, ~30 s):**
   Zenodo `15845309` omits `KA08`. Stage just `KA08.npz` and `manifest.csv` (13 MB instead of the full 437 MB store), push with `remote/box data push`, merge, and rehash:
   ```bash
   mkdir -p /tmp/pu_ka08 && cp data/pu/prepared_pu/KA08.npz data/pu/prepared_pu/manifest.csv /tmp/pu_ka08/
   remote/box data push /tmp/pu_ka08/ tmp_pu_v1/
   rm -rf /tmp/pu_ka08
   remote/box ssh 'cd work/vibration_anomaly_detection && ~/work/venv/bin/python remote/datasets/condense_pu.py \
     --merge-v1 /mnt/vault/tmp_pu_v1 \
     --out /mnt/vault/datasets/paderborn/zenodo-15845309/condensed && \
     ~/work/venv/bin/python -I remote/datasets/fetch.py --vault /mnt/vault rehash paderborn && \
     rm -rf /mnt/vault/tmp_pu_v1'
   ```
3. **Wave 2 — `p4bank-1` (12 kHz) and `p4bank-2` (`*_hr` native) sets (~11.0 GB on vault):**
   - **Fast/small sets first** (`jnu`, `dlr`, `pla`, `dirg`, `sqv`, `upm_a/b/c`, `uos_a/b/c`, plus their `_hr` twins):
     ```bash
     remote/box data fetch jnu jnu_hr dlr dlr_hr pla dirg dirg_hr sqv sqv_hr upm_a upm_a_hr upm_b upm_b_hr upm_c upm_c_hr uos_a uos_b uos_c
     ```
   - **Large sets (`mafaulda` 7.4 GB raw, `sdust` 19.2 GB raw, `saarland` 38.8 GB raw) — avoid downloading twice:**
     `fetch.py` skips downloading whenever `<file>.part` already exists with the exact expected byte size, verifies its checksum, and condenses it. So fetch each pair one at a time using `--keep-raw` for the 12 kHz run, hardlink the raw files to `*.part` in the `_hr` scratch directory, run the `_hr` fetch, and clean scratch before the next large dataset:
     ```bash
     # Example for saarland + saarland_hr (saves re-downloading 38.8 GB):
     remote/box run fetch-saarland-pair -- bash -c '
       F="~/work/venv/bin/python -I ~/work/vibration_anomaly_detection/remote/datasets/fetch.py --vault /mnt/vault --scratch ~/work/scratch --repo ~/work/vibration_anomaly_detection"
       eval $F fetch saarland --keep-raw
       src=~/work/scratch/saarland/zenodo-15376389/raw
       dst=~/work/scratch/saarland_hr/zenodo-15376389-native/raw
       mkdir -p "$dst"
       for f in "$src"/*; do ln "$f" "$dst/$(basename "$f").part"; done
       eval $F fetch saarland_hr
       rm -rf ~/work/scratch/saarland ~/work/scratch/saarland_hr
     '
     ```
     Repeat the same pattern for `sdust` + `sdust_hr` (`19.2 GB` raw; note `sdust` has subdirectories under `raw/`, so preserve relative paths if hardlinking or simply run `fetch sdust_hr` directly since GitHub pulls fast) and `mafaulda` + `mafaulda_hr` (`7.4 GB` raw).
4. **Wave 3 — Pin or seal Phase 3 exam (`ferrara` + `kaist_rtf`):**
   ```bash
   remote/box data fetch ferrara kaist_rtf
   ```
5. **Verify every checksum against the 26 committed manifests + create manifests for the 10 new `*_hr` sets:**
   ```bash
   remote/box data verify all
   remote/box data manifests
   ```
   Review `remote/datasets/manifests/*_hr.json` and commit them on the Mac.
6. **Restore existing `outputs/` caches to the new vault (or regenerate `cache2` in 2 min):**
   To immediately run `WP30` and `WP31a` without regenerating `p4/cache` and `p4/cache2`:
   ```bash
   # Push local outputs/p4/cache and outputs/p4/cache2 (~209 MB) to the vault
   remote/box data push outputs/p4/cache/ projects/vibration_anomaly_detection/outputs/p4/cache/
   remote/box data push outputs/p4/cache2/ projects/vibration_anomaly_detection/outputs/p4/cache2/
   ```
   *(Alternatively, stage the 18 sets and run `scripts/analysis/p4_cache.py` + `p4_v111.py` on the box in ~3 minutes.)*

---

### Phase D — Resume Project Development (Phase 5: `WP30` → `WP36`)

Follow the binding compute sequence in `MASTER_PLAN.md §5`:

1. **Step 1 — WP30: Healthy-data requirement (`notes/39`, CPU box, ~2–3 h):**
   `p5_coverage.py` reads only `outputs/p4/cache2/` (already verified):
   ```bash
   remote/box run wp30-baseline-check -- python3 scripts/analysis/p5_coverage.py --check-baseline
   remote/box run wp30-coverage -- python3 scripts/analysis/p5_coverage.py
   remote/box pull
   ```
   Deliverables: `outputs/p5/wp30/{rows.csv, reference_minutes.csv, report.md, summary.json}` — establishes how many speeds, what spacing, how many minutes, and the abstain ratio $r^*$.

2. **Step 2 — WP31: Bandwidth & demodulation bands (`notes/40`, CPU box, ~1–2 h):**
   Stage the native-rate sets (`*_hr`) plus `hust` and `ottawa_2018`, then run audit, feature caching, and evaluation:
   ```bash
   remote/box stage hust ottawa_2018 jnu_hr dlr_hr dirg_hr sqv_hr upm_a_hr upm_b_hr upm_c_hr mafaulda_hr sdust_hr saarland_hr
   remote/box run wp31a-audit -- python3 scripts/analysis/p5_band.py audit
   remote/box run wp31c-cache -- python3 scripts/analysis/p5_band.py cache --jobs 8
   remote/box run wp31c-eval -- python3 scripts/analysis/p5_band.py eval
   remote/box pull
   ```
   *(Run `remote/box down` when finished with the CPU box and end the hourly compute rental.)*

3. **Step 3 — WP32: Typing that transfers (`MASTER_PLAN.md §5`, CPU box):**
   - Sourced bearing geometries for all bank sets + speed data-quality rule (SDUST).
   - Physics typing v2 (multi-band + sidebands/ball/cage/1× + `"unknown"`).
   - Real-residual transplant typer (`cosine-prototype` head, leave-one-group-out) + HRPD baseline.

4. **Step 4 — WP33: Learned model across bearings, second attempt (Rent GPU Box — RTX 3090):**
   - When ready for WP33, rent an **hourly RTX 3090 box** with your `120 GB` vault attached.
   - `remote/box up <GPU_IP>` mounts the vault and restores all datasets, `outputs/p5/cache_band/`, and caches in ~30 s.
   - Train multi-band z + transplanted residual models (5 seeds, leave-one-group-out); `.pt` checkpoints sync every 60 s to `/mnt/vault/projects/vibration_anomaly_detection/outputs/`.

5. **Step 5 — WP34–WP36: Expansion, Freeze + Exam, Owner Report:**
   - **WP34:** Add `unsw`, `hust_hz` (Mac → `remote/box data push`), Tier 2 multi-speed sets (`vibrobox`, `mcc5_thu`, etc.), and speed-from-vibration for unmeasured varying-speed records.
   - **WP35:** Freeze `v1.2`, run field-realism sets (`sca`, `wind_turbine`), then unseal `ferrara` + `kaist_rtf` (`fetch.py unseal ... --confirm P3-EXAM`) once.
   - **WP36:** Compile the owner-facing requirements report (speeds, minutes, sensor sample rate, expected detection/FA, abstain behavior).

---

## 4. Operational Reminders (Preventing Future Data Loss)

- **Always run `remote/box down` before ending any compute rental:** It runs a final `syncd`, pulls JSON/CSV/MD/log evidence to the Mac, and cleanly unmounts `/mnt/vault`.
- **Keep manifests in Git:** Whenever you fetch a new dataset (`*_hr`, `unsw`, `sca`, etc.), run `remote/box data manifests` and commit `remote/datasets/manifests/*.json` so any future vault rebuild can be verified byte-for-byte.
- **Note the monthly storage expiry date:** Add a calendar reminder 5 days before the monthly storage renewal so datasets and un-pulled `.pt` checkpoints don't expire unexpectedly.
