# AI Agent Handoff — Phase 5 on RTX 3090 (`95.156.252.155`)

> **Start here.** This file summarizes the live GPU environment, persistent vault datasets, `remote/box` workflow, and immediate next steps for Phase 5 (`WP30–WP35`).

---

## 1. Active Environment (`2026-12-17`)

- **GPU Server:** `95.156.252.155` (`multidata-f1-1217`), user `homa` (SSH key already installed via `remote/.known_hosts` and `remote/.box.env`).
- **Hardware:** `NVIDIA GeForce RTX 3090` (`24,576 MiB` VRAM, driver `580.178.04`), `8` CPU cores, `29 GiB` RAM, `73 GB` free SSD.
- **Python / CUDA:** `/home/homa/work/venv/bin/python` (`Python 3.10.12`, `torch 2.11.0+cu128`, `cuda=True`). Verified `153 passed, 1 skipped` on `pytest -q -k "not slow"`.
- **Persistent Vault (`/mnt/vault`):** `50 GB` (`49 GiB` formatted ext4, `46G` used, `3.8G` free). Mounted at `/mnt/vault` and synced every 60s by `syncd`.
- **Restored State on SSD:**
  - Repo synced to `~/work/vibration_anomaly_detection`
  - `outputs/` (`1.2 GB`, including `outputs/p5/cache_band/`) restored from `/mnt/vault/projects/vibration_anomaly_detection/outputs/`
  - Default staged datasets: `cwru:de12` (`~/work/data/cwru_de12`) and `paderborn:v1` (`~/work/data/paderborn_v1`)

---

## 2. How to Work on the Server (`remote/box`)

Run all commands from the local repo root using [remote/box](remote/box) (see [remote/README.md](remote/README.md) for full details):

```bash
remote/box status                      # GPU, vault usage, dataset status, syncd, recent runs
remote/box push                        # Sync tracked + uncommitted local code to ~/work/vibration_anomaly_detection
remote/box run NAME -- CMD...          # Push code + launch detached run on the server (survives disconnects)
remote/box logs RUN [-f]               # Tail a run's log (RUN can be id, substring, or "last")
remote/box stage NAME[:PART]...        # Symlink/stage vault dataset onto SSD
remote/box pull [--all]                # Pull vault outputs/ and runs/ back to local outputs/
remote/box ssh [CMD...]                # Interactive shell or one-off command on 95.156.252.155
remote/box down                        # Final sync + pull + unmount /mnt/vault (ALWAYS run before ending rental)
```

**Important operational rules:**
- `remote/box push` builds its file list from `git ls-files` — `git add` any newly created files before pushing or running `remote/box data verify`.
- Write outputs inside `outputs/` in the repo on the server; `syncd` copies them to `/mnt/vault/projects/vibration_anomaly_detection/outputs/` every 60s.
- Never bypass Cloudflare/CAPTCHA on Mendeley (`data.mendeley.com` returns `403 cf-mitigated: challenge`).

---

## 3. Vault Datasets (`33` Complete, `3` Partial, `8` Unfetched)

All dataset definitions and checksums are in [remote/datasets/registry.yaml](remote/datasets/registry.yaml) and [remote/datasets/manifests/](remote/datasets/manifests).

- **Complete `p4bank-1` (`12 kHz`):** `jnu`, `dirg`, `sdust`, `sqv`, `mafaulda`, `saarland`, `upm_a`, `upm_b`, `upm_c`
- **Complete `*_hr` (native `fs`, trimmed channels/duration):** `jnu_hr`, `dirg_hr`, `sdust_hr`, `sqv_hr`, `mafaulda_hr`, `saarland_hr`, `upm_a_hr`, `upm_b_hr`, `upm_c_hr`
- **Complete `*_hr_full` (all channels / full duration):**
  - `dirg_hr_full` (`6` ch, `51.2 kHz`, `698M`)
  - `sdust_hr_full` (`6` ch, `25.6 kHz`, `4.5G`)
  - `saarland_hr_full` (`3` axes, full `60 s`, `20 kHz`, `7.8G`)
- **Complete standalone / new WP34 sets:** `cwru` (`631M`), `mfpt` (`41M`), `paderborn` (`1.7G`), `paderborn_ldm` (`6.9G`), `xjtu_sy` (`2.3G`), `femto` (`467M`), `unsw` (`524M`), `seu` (`764M`), `arkansas` (`2.9G`, `6400 Hz`, 8 ch), `nln_emp` (`5.2G`, `20 kHz`, 5 ch)
- **SEALED (`WP35` exam only — DO NOT train, tune, or inspect until WP35 freeze):**
  - `ims` (`1013M`), `wind_turbine` (`215M`)
- **Blocked on Mendeley (`11` sets, require manual browser download + `remote/box data push`):**
  - Partial (`3`): `hust`, `ottawa_2018`, `ottawa_2023`
  - Unfetched (`8`): `dlr`, `dlr_hr`, `pla`, `uos_a`, `uos_b`, `uos_c`, `ferrara` (`sealed`), `kaist_rtf` (`sealed`)

> **Space tip:** `/mnt/vault` has `3.8G` free. If more space is needed for checkpoints or Mendeley uploads, the older trimmed `dirg_hr` (`0.24 GB`), `sdust_hr` (`1.60 GB`), and `saarland_hr` (`2.76 GB`) overlap with `*_hr_full` (`~4.6 GB` reclaimable).

---

## 4. Where the Research Is & What to Do Next

Read these first before running experiments:
1. [MASTER_PLAN.md](MASTER_PLAN.md) — §0 (current status) and §5 (Phase 5 `WP30–WP36`)
2. [notes/39_p5_wp30_healthy_data_requirement.md](notes/39_p5_wp30_healthy_data_requirement.md) — WP30 healthy-data requirement
3. [notes/40_p5_wp31_bandwidth.md](notes/40_p5_wp31_bandwidth.md) — preliminary WP31 bandwidth results on 9/12 `*_hr` sets

**Immediate GPU / Phase 5 work on the RTX 3090:**
- **WP31 / WP34 follow-up:** Re-run / extend bandwidth and multi-channel experiments using `dirg_hr_full`, `sdust_hr_full`, `saarland_hr_full`, `nln_emp`, `arkansas`, `unsw`, `seu`, and `femto`.
- **WP32 (transferable fault typing):** Train and evaluate cross-rig/cross-bearing fault typing without target faults.
- **WP33 (RTX 3090 representation / foundation model):** Train/freeze the v1.2 representation on the RTX 3090 (now that CUDA 12.8 / 24 GB VRAM is ready).
- **WP35 (sealed exam):** Only after freezing v1.2, evaluate once on `ims` and `wind_turbine` (plus `ferrara` / `kaist_rtf` if uploaded).
