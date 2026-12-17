"""Path 2 Step 0 (v2): Extract angle-aligned multi-band log-STFT cache onto fast SSD.

Fixes the 32 Hz temporal-Nyquist aliasing of 64x64 pooled STFTs:
  - Resample signal to 25.6 kHz
  - Compute high-rate STFT (n_fft=128, hop_length=8 -> 3200 Hz frame rate, 1600 Hz modulation Nyquist)
  - Pool 64 freq bins -> 24 carrier bands (0..12.8 kHz)
  - Slice 16-revolution windows (8-rev hop) and pool along time/angle to 512 frames
    -> 32 frames/rev -> 16.0 orders modulation Nyquist at EVERY shaft speed!
  - Output shape: (N, 1, 24, 512) float16

Usage:
    python scripts/analysis/p5_path2_cache.py --datasets cwru paderborn ... --jobs 8
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

from domain_adaptation.bearings import lookup  # noqa: E402
from domain_adaptation.data import bank as B  # noqa: E402
from domain_adaptation.data import public_datasets as pdx  # noqa: E402
from domain_adaptation.data.pu_loader import PreparedPUStore  # noqa: E402
from domain_adaptation.features.physics_v2 import bsf as calc_bsf  # noqa: E402
from envelope_cache import PU_STORE  # noqa: E402
from p4_baselines import halves  # noqa: E402
from p5_bank_build import (  # noqa: E402
    ALL_DATASETS,
    DATASET_META,
    _load_seu_csv,
    _seu_label,
    list_items,
)
from p5_bank_parity import PARITY_MAP  # noqa: E402

OUT_SSD = Path("/home/homa/work/cache_p2_stft")
FS_TARGET = 25600
N_FFT = 128
HOP_STFT = 8          # 25600 / 8 = 3200 frames/sec -> 1600 Hz modulation Nyquist
N_REVS = 16.0         # 16 shaft revolutions per window
HOP_REVS = 8.0
ANG_FRAMES = 512      # 32 frames/rev -> 16 orders modulation Nyquist
FREQ_BANDS = 24
MAX_WIN_PER_REC = 24


def _geom_vec(geom) -> tuple[float, float, float, float, float]:
    if geom is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    return float(geom.bpfo), float(geom.bpfi), float(calc_bsf(geom)), float(geom.ftf), 1.0


def _resample_25600(x: np.ndarray, fs: float) -> np.ndarray:
    fs_i = int(round(fs))
    if fs_i == FS_TARGET:
        return x
    r = Fraction(FS_TARGET, fs_i).limit_denominator(256)
    return resample_poly(x, r.numerator, r.denominator)


def _stft_angle_aligned(w: np.ndarray) -> np.ndarray:
    """Compute (1, 24, 512) float16 log-STFT for a single window of arbitrary length >= 256."""
    t = torch.from_numpy(w.astype(np.float32))
    t = t - t.mean()
    win = torch.hann_window(N_FFT)
    s = torch.stft(t, n_fft=N_FFT, hop_length=HOP_STFT, window=win, return_complex=True).abs()
    ls = torch.log(s[1:, :] + 1e-6)  # (64, T_frames)
    p = F.adaptive_avg_pool2d(ls.unsqueeze(0).unsqueeze(0), (FREQ_BANDS, ANG_FRAMES)).squeeze(0)  # (1, 24, 512)
    return p.numpy().astype(np.float16)


def _extract_stft_windows(
    x_raw: np.ndarray,
    fs_raw: float,
    rpm: float | None,
    phase_revs: np.ndarray | None,
    base_meta: dict,
) -> tuple[list[dict], np.ndarray]:
    if phase_revs is None and (rpm is None or not np.isfinite(rpm) or rpm <= 0):
        return [], np.empty((0, 1, FREQ_BANDS, ANG_FRAMES), dtype=np.float16)

    x = _resample_25600(np.asarray(x_raw, dtype=np.float64), fs_raw)
    rows, specs = [], []

    if phase_revs is None:
        revs_per_sec = rpm / 60.0
        # For very slow rigs (arkansas 25-75 rpm), cap window to recording length if < 16 revs
        win_sec = min(N_REVS / revs_per_sec, len(x) / FS_TARGET)
        win = max(int(round(FS_TARGET * win_sec)), 512)
        hop = max(int(round(FS_TARGET * (HOP_REVS / revs_per_sec))), 256)
        starts = list(range(0, max(1, len(x) - win + 1), hop))
        if len(starts) > MAX_WIN_PER_REC:
            idx = np.linspace(0, len(starts) - 1, MAX_WIN_PER_REC, dtype=int)
            starts = [starts[j] for j in idx]
        for i, s in enumerate(starts):
            w = x[s : s + win]
            if len(w) < 256:
                continue
            specs.append(_stft_angle_aligned(w))
            rows.append({**base_meta, "win": i, "t0": round(s / FS_TARGET, 4), "rpm": float(rpm)})
    else:
        phase = np.interp(np.arange(len(x)) / FS_TARGET, np.arange(len(phase_revs)) / fs_raw, phase_revs)
        starts = np.searchsorted(phase, phase[0] + np.arange(0, max(1e-3, phase[-1] - phase[0] - N_REVS), HOP_REVS))
        if len(starts) > MAX_WIN_PER_REC:
            idx = np.linspace(0, len(starts) - 1, MAX_WIN_PER_REC, dtype=int)
            starts = starts[idx]
        for i, a in enumerate(starts):
            b_ = np.searchsorted(phase, phase[a] + N_REVS)
            if b_ >= len(x) or b_ <= a + 256:
                continue
            # Light angular resampling of the window so instantaneous speed variations are removed
            ph_seg = phase[a:b_]
            n_samp = max(512, b_ - a)
            t_grid = np.linspace(ph_seg[0], ph_seg[-1], n_samp)
            w = np.interp(t_grid, ph_seg, x[a:b_])
            rpm_w = 60.0 * N_REVS / ((b_ - a) / FS_TARGET)
            specs.append(_stft_angle_aligned(w))
            rows.append({**base_meta, "win": i, "t0": round(a / FS_TARGET, 4), "rpm": float(rpm_w)})

    if not rows:
        return [], np.empty((0, 1, FREQ_BANDS, ANG_FRAMES), dtype=np.float16)
    return rows, np.stack(specs, axis=0)


def _worker(item: dict) -> tuple[list[dict], np.ndarray]:
    ds = item["ds"]
    group, geom_name = DATASET_META[ds]
    geom = lookup(geom_name) if geom_name else None
    bpfo, bpfi, bsf_v, ftf, gmask = _geom_vec(geom)

    def _base(unit, cond, rec, label, rpm_nom, dm="", load="", pos=""):
        return {
            "dataset": ds, "group": group, "unit": unit, "condition": cond, "recording": rec,
            "label": int(label), "rpm_nominal": float(rpm_nom) if rpm_nom is not None else np.nan,
            "damage_mode": dm, "load": load, "position": pos,
            "bpfo": bpfo, "bpfi": bpfi, "bsf": bsf_v, "ftf": ftf, "geom_mask": gmask,
        }

    if item["kind"] == "bank":
        root, row = Path(item["root"]), item["row"]
        sig = B.load_signal(root, row, channel=0)
        fs = B.rate(row)
        ph = B.phase_revs(root, row, len(sig)) if int(row["varying_speed"]) else None
        rpm = B._num(row["rpm"])
        bm = _base(str(row["unit"]), str(row["condition"]), str(row["rec_id"]), int(row["label"]), rpm,
                   str(row.get("damage_mode", "")), str(row.get("load", "")), str(row.get("position", "")))
        return _extract_stft_windows(sig, fs, rpm, ph, bm)

    if item["kind"] == "cwru":
        sig = np.asarray(np.load(item["path"])["DE"]).squeeze()
        stem = Path(item["path"]).stem
        bm = _base("cwru/rig", str(int(item["rpm"])), stem, item["label"], item["rpm"],
                   "none" if item["label"] == 0 else "artificial")
        return _extract_stft_windows(sig, 12000.0, item["rpm"], None, bm)

    if item["kind"] == "pu":
        r = item["row"]
        sig = np.asarray(PreparedPUStore(PU_STORE).load(r["code"], r["condition"], int(r["run"]))).squeeze()
        fs_hz = float(r.get("fs_hz", 12000.0))
        bm = _base(str(r["code"]), str(r["condition"]), f"{r['code']}_{r['condition']}_{r['run']}",
                   int(r["universal_label"]), float(r["rpm"]), str(r.get("damage_mode", "")))
        return _extract_stft_windows(sig, fs_hz, float(r["rpm"]), None, bm)

    if item["kind"] == "ldm":
        rows_all, sp_all = [], []
        for rec in pdx.ldm_records(Path("data/paderborn_ldm"), item["bearing"], 0):
            if not np.isfinite(rec.rpm) or rec.rpm < 1000:
                continue
            bm = _base(rec.unit, rec.condition, rec.recording, rec.label, rec.rpm, "real")
            r, s = _extract_stft_windows(rec.signal, rec.fs, rec.rpm, rec.phase_revs, bm)
            if len(r):
                rows_all.extend(r); sp_all.append(s)
        return (rows_all, np.concatenate(sp_all, axis=0)) if rows_all else ([], np.empty((0, 1, FREQ_BANDS, ANG_FRAMES), np.float16))

    if item["kind"] == "xjtu":
        rows_all, sp_all = [], []
        for rec in pdx.xjtu_records(Path("data/xjtu_sy"), item["bearing"], 0):
            bm = _base(rec.unit, rec.condition, rec.recording, rec.label, rec.rpm, "real")
            r, s = _extract_stft_windows(rec.signal, rec.fs, rec.rpm, None, bm)
            if len(r):
                rows_all.extend(r); sp_all.append(s)
        return (rows_all, np.concatenate(sp_all, axis=0)) if rows_all else ([], np.empty((0, 1, FREQ_BANDS, ANG_FRAMES), np.float16))

    if item["kind"] == "mfpt":
        rec = list(pdx.mfpt(Path("data/mfpt")))[item["idx"]]
        bm = _base("mfpt/rig", rec.condition, rec.recording, rec.label, rec.rpm, "artificial", rec.condition)
        return _extract_stft_windows(rec.signal, rec.fs, rec.rpm, None, bm)

    if item["kind"] == "seu":
        p = Path(item["path"])
        sig = _load_seu_csv(p)[:, 0]
        lbl, dm = _seu_label(p.stem)
        parts = p.stem.split("_")
        rpm = (float(parts[1]) if len(parts) >= 2 else 20.0) * 60.0
        cond = f"{parts[1]}Hz_{parts[2]}V" if len(parts) >= 3 else p.stem
        bm = _base("seu/rig", cond, p.stem, lbl, rpm, dm, parts[2] if len(parts) >= 3 else "")
        return _extract_stft_windows(sig, 5120.0, rpm, None, bm)

    if item["kind"] == "unsw":
        df = pd.read_parquet(item["path"])
        row = df.iloc[item["idx"]]
        sig = np.asarray(row["signal"], dtype=np.float64)
        rpm = float(row["speed"]) * 60.0
        tnum = int(row["test_number"])
        bm = _base(f"unsw/test{tnum}", f"test{tnum}", f"test{tnum}_{item['idx']:03d}", 2, rpm, "real", str(row["radial_load"]))
        return _extract_stft_windows(sig, float(row["sampling_frequency"]), rpm, None, bm)

    return [], np.empty((0, 1, FREQ_BANDS, ANG_FRAMES), dtype=np.float16)


def build_dataset(ds: str, jobs: int) -> None:
    OUT_SSD.mkdir(parents=True, exist_ok=True)
    mp = OUT_SSD / f"{ds}_meta.parquet"
    npzp = OUT_SSD / f"{ds}.npz"
    t0 = time.time()
    items = list_items(ds)
    all_rows, all_sp = [], []
    with ProcessPoolExecutor(jobs) as ex:
        for r, s in ex.map(_worker, items, chunksize=2):
            if len(r):
                all_rows.extend(r)
                all_sp.append(s)
    if not all_rows:
        print(f"[{ds}] 0 windows", flush=True)
        return
    df = pd.DataFrame(all_rows)
    df["recording"] = df["recording"].astype(str)
    df["condition"] = df["condition"].astype(str)
    df = halves(PARITY_MAP.get(ds, ds), df)
    sp = np.concatenate(all_sp, axis=0)
    df.to_parquet(mp, index=False)
    np.savez(npzp, X_stft=sp)
    print(f"[{ds}] {len(df)} windows, shape={sp.shape}, {npzp.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=ALL_DATASETS)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    for ds in a.datasets:
        build_dataset(ds, a.jobs)


if __name__ == "__main__":
    main()
