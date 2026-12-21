"""Step 0: Unified high-variation multi-band feature bank (p5bank-v1).

Extracts multi-band CPW + squared-envelope order spectra at native sample rate
(capped at 51.2 kHz) for all complete dev datasets on /mnt/vault:
  - View 1 (geometry-free): 135 interpolated order bins (0.5-20 orders) x 7 bands
  - View 2 (geometry-aligned, when geometry is known): 17 V2_NAMES x 7 bands
  - Multi-channel tensor (float16) for multi-channel rigs
  - Cross-dataset SHA-256 / head-5s duplicate check (e.g. SEU vs CWRU)

Usage:
    python scripts/analysis/p5_bank_build.py --jobs 8
    python scripts/analysis/p5_bank_build.py --datasets seu unsw --jobs 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

import p4_cache  # noqa: E402
from domain_adaptation.bearings import lookup  # noqa: E402
from domain_adaptation.data import bank as B  # noqa: E402
from domain_adaptation.data import public_datasets as pdx  # noqa: E402
from domain_adaptation.data.pu_loader import PreparedPUStore  # noqa: E402
from domain_adaptation.features.cot import angle_resample, time_envelope  # noqa: E402
from domain_adaptation.features.geofree import BIN_NAMES, _spectrum  # noqa: E402
from domain_adaptation.features.geofree2 import read_bins_interp  # noqa: E402
from domain_adaptation.features.physics_v2 import V2_NAMES, read_families  # noqa: E402
from envelope_cache import CWRU_RAW, PU_CODES, PU_STORE  # noqa: E402

OUT = Path("outputs/p5/bank_v1")
RHO_CAP = 51200
COT_REVS, COT_HOP, COT_SPR = 20, 10, 128

# 7 canonical bands: None (whitened full) + 6 sub-bands
BASE_BANDS: list[tuple[int, int] | None] = [
    None,
    (500, 2000),
    (2000, 4000),
    (4000, 6500),
    (6500, 10000),
    (10000, 16000),
    (16000, 24000),
]

# Dataset -> (LOGO group, bearing catalog name or None)
DATASET_META: dict[str, tuple[str, str | None]] = {
    "cwru": ("G01_cwru", "SKF 6205-2RS JEM"),
    "paderborn": ("G02_paderborn", "6203 (Paderborn KAt)"),
    "paderborn_ldm": ("G02_paderborn", "61806-2RS"),
    "sqv_hr": ("G03_spectraquest", "NSK 6203ZZ"),
    "mafaulda_hr": ("G03_spectraquest", "MAFAULDA ABVT"),
    "mfpt": ("G05_mfpt", "MFPT test bearing"),
    "xjtu_sy": ("G07_xjtu", "LDK UER204"),
    "dirg_hr_full": ("G10_dirg", "DIRG B1 roller"),
    "unsw": ("G11_unsw", None),
    "saarland_hr_full": ("G12_saarland", "NU206-E-XL-TVP2 (Saarland)"),
    "sdust_hr_full": ("G15_sdust", "SDUST 6205"),
    "jnu_hr": ("G16_jnu", None),
    "nln_emp": ("G17_nln_emp", None),
    "upm_a_hr": ("G18_upm", None),
    "upm_b_hr": ("G18_upm", None),
    "upm_c_hr": ("G18_upm", None),
    "arkansas": ("G20_arkansas", None),
    "seu": ("G21_seu", None),
}

ALL_DATASETS = list(DATASET_META.keys())
BANK_HR_SETS = [
    "jnu_hr", "dirg_hr_full", "sdust_hr_full", "saarland_hr_full",
    "sqv_hr", "mafaulda_hr", "upm_a_hr", "upm_b_hr", "upm_c_hr",
    "nln_emp", "arkansas",
]


def active_bands(fs: float) -> list[tuple[int, tuple[int, int] | None]]:
    """Return (band_idx, band_hz) for bands whose upper edge fits below Nyquist."""
    nyq = fs / 2.0
    out = []
    for k, b in enumerate(BASE_BANDS):
        if b is None:
            out.append((k, None))
        elif k == 3 and nyq <= 6500 and nyq > 4200:
            # 12 kHz sets: [4000, 5800] Hz
            out.append((k, (4000, min(5800, int(nyq - 200)))))
        elif b[1] < nyq:
            out.append((k, b))
    return out


def resample_to_cap(x: np.ndarray, fs: float, rho: int = RHO_CAP) -> tuple[np.ndarray, float]:
    target = min(int(round(fs)), rho)
    if target == int(round(fs)):
        return x, float(fs)
    r = Fraction(target, int(round(fs))).limit_denominator(1000)
    return resample_poly(x, r.numerator, r.denominator), float(target)


def _sig_hash(x: np.ndarray, fs: float) -> tuple[str, str]:
    arr = np.asarray(x, dtype=np.float32)
    h_full = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
    n5 = min(len(arr), int(round(fs * 5)))
    h_head = hashlib.sha256(arr[:n5].tobytes()).hexdigest()[:16]
    return h_full, h_head


# ------------------------------------------------------------------ Loaders

def _seu_label(name: str) -> tuple[int, str]:
    low = name.lower()
    if low.startswith("health"):
        return 0, "none"
    if low.startswith("inner"):
        return 1, "artificial"
    if low.startswith("outer"):
        return 2, "artificial"
    if low.startswith("ball"):
        return 3, "artificial"
    return 5, "artificial"  # comb


def _load_seu_csv(path: Path) -> np.ndarray:
    lines = path.read_text(errors="replace").splitlines()
    start = 0
    for idx, line in enumerate(lines[:30]):
        if line.strip().startswith("Data"):
            start = idx + 1
            break
    sep = "," if "," in lines[start] else r"\s+"
    df = pd.read_csv(path, skiprows=start, sep=sep, header=None, dtype=np.float64)
    return df.iloc[:, :8].to_numpy(dtype=np.float64)


def list_items(ds: str) -> list[dict]:
    if ds in BANK_HR_SETS:
        root = Path("data") / ds
        recs = B.records(root)
        keep = recs[p4_cache.usable(recs)]
        return [{"ds": ds, "kind": "bank", "root": str(root), "row": r} for r in keep.to_dict("records")]
    if ds == "cwru":
        items = []
        for p in sorted(CWRU_RAW.glob("*.npz")):
            stem = p.stem
            parts = stem.split("_")
            rpm = float(parts[0])
            lbl_s = parts[1] if len(parts) > 1 else "Normal"
            label = 0 if "Normal" in stem else (1 if lbl_s == "IR" else (2 if lbl_s == "OR" else 3))
            items.append({"ds": ds, "kind": "cwru", "path": str(p), "rpm": rpm, "label": label})
        return items
    if ds == "paderborn":
        store = PreparedPUStore(PU_STORE)
        cat = store.catalog(PU_CODES)
        return [{"ds": ds, "kind": "pu", "row": r} for r in cat.to_dict("records")]
    if ds == "paderborn_ldm":
        return [{"ds": ds, "kind": "ldm", "bearing": b} for b in pdx.ldm_bearings(Path("data/paderborn_ldm"))]
    if ds == "xjtu_sy":
        df = pdx.xjtu_bearings(Path("data/xjtu_sy"))
        return [{"ds": ds, "kind": "xjtu", "bearing": b} for b in df["bearing"].unique()]
    if ds == "mfpt":
        return [{"ds": ds, "kind": "mfpt", "idx": i} for i in range(20)]
    if ds == "seu":
        files = sorted((Path("data/seu/gearbox/bearingset")).glob("*.csv"))
        return [{"ds": ds, "kind": "seu", "path": str(p)} for p in files]
    if ds == "unsw":
        files = sorted(Path("data/unsw").rglob("*.parquet"))
        items = []
        for fp in files:
            df = pd.read_parquet(fp, columns=["test_number"])
            for i in range(len(df)):
                items.append({"ds": ds, "kind": "unsw", "path": str(fp), "idx": i})
        return items
    raise ValueError(f"Unknown dataset: {ds}")


def _extract_windows_for_signal(
    x_raw: np.ndarray,
    fs_raw: float,
    rpm: float | None,
    phase_revs: np.ndarray | None,
    geom,
    base_meta: dict,
    win_sec: float = 1.0,
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Extract (rows_meta, X_bins [W, 7, 135], X_geom [W, 7, 17]) for 1 channel."""
    x, fs = resample_to_cap(np.asarray(x_raw, dtype=np.float64), fs_raw, RHO_CAP)
    bands = active_bands(fs)
    n_bands = len(bands)

    rows = []
    bins_list = []
    geom_list = []

    if phase_revs is None:
        win = max(int(round(fs * win_sec)), 64)
        hop = max(win // 2, 32)
        if rpm is None or not np.isfinite(rpm) or rpm <= 0:
            return [], np.empty((0, 7, 135), np.float32), np.empty((0, 7, 17), np.float32)
        for i, s in enumerate(range(0, len(x) - win + 1, hop)):
            w = x[s : s + win]
            xb = np.full((7, 135), np.nan, dtype=np.float32)
            xg = np.full((7, 17), np.nan, dtype=np.float32)
            for k, b in bands:
                env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                f, spec = _spectrum(env, 1.0 / fs)
                orders = f / (rpm / 60.0)
                xb[k] = np.fromiter(read_bins_interp(orders, spec).values(), dtype=np.float32, count=135)
                if geom is not None:
                    xg[k] = np.fromiter(read_families(orders, spec, geom).values(), dtype=np.float32, count=17)
            rows.append({**base_meta, "win": i, "t0": round(s / fs, 4), "rpm": float(rpm), "fs_used": fs, "n_bands": n_bands})
            bins_list.append(xb)
            geom_list.append(xg)
    else:
        phase = np.interp(np.arange(len(x)) / fs, np.arange(len(phase_revs)) / fs_raw, phase_revs)
        starts = np.searchsorted(phase, phase[0] + np.arange(0, phase[-1] - phase[0], COT_HOP))
        for i, a in enumerate(starts):
            b_ = np.searchsorted(phase, phase[a] + COT_REVS)
            if b_ >= len(x):
                break
            w, ph = x[a:b_], phase[a:b_]
            xb = np.full((7, 135), np.nan, dtype=np.float32)
            xg = np.full((7, 17), np.nan, dtype=np.float32)
            for k, b in bands:
                env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                env_a, _ = angle_resample(env, ph, COT_SPR)
                o, spec = _spectrum(env_a, 1.0 / COT_SPR)
                xb[k] = np.fromiter(read_bins_interp(o, spec).values(), dtype=np.float32, count=135)
                if geom is not None:
                    xg[k] = np.fromiter(read_families(o, spec, geom).values(), dtype=np.float32, count=17)
            rpm_w = 60.0 * COT_REVS / ((b_ - a) / fs)
            rows.append({**base_meta, "win": i, "t0": round(a / fs, 4), "rpm": float(rpm_w), "fs_used": fs, "n_bands": n_bands})
            bins_list.append(xb)
            geom_list.append(xg)

    if not rows:
        return [], np.empty((0, 7, 135), np.float32), np.empty((0, 7, 17), np.float32)
    return rows, np.stack(bins_list), np.stack(geom_list)


def _process_record(
    ds: str,
    sig_mc: np.ndarray,  # shape (T, C) or (T,)
    fs: float,
    unit: str,
    condition: str,
    recording: str,
    label: int,
    rpm: float | None,
    phase_revs: np.ndarray | None,
    extra: dict,
    geom,
    win_sec: float = 1.0,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray | None, dict]:
    if sig_mc.ndim == 1:
        sig_mc = sig_mc[:, None]
    n_ch = sig_mc.shape[1]
    h_full, h_head = _sig_hash(sig_mc[:, 0], fs)
    digest = {"dataset": ds, "recording": recording, "sha256": h_full, "sha256_head5s": h_head, "n": len(sig_mc), "fs": fs, "n_ch": n_ch}

    group, _ = DATASET_META[ds]
    base = {
        "dataset": ds,
        "group": group,
        "unit": unit,
        "condition": condition,
        "recording": recording,
        "label": int(label),
        "state": "healthy" if int(label) == 0 else "faulty",
        "sha256_head": h_head,
        **extra,
    }
    rows, xb0, xg0 = _extract_windows_for_signal(sig_mc[:, 0], fs, rpm, phase_revs, geom, base, win_sec=win_sec)
    if len(rows) == 0 or n_ch == 1:
        return rows, xb0, xg0, None, digest

    # Extract remaining channels for multi-channel consensus (float16)
    ch_bins = [xb0.astype(np.float16)]
    for c in range(1, n_ch):
        _, xbc, _ = _extract_windows_for_signal(sig_mc[:, c], fs, rpm, phase_revs, None, base, win_sec=win_sec)
        if len(xbc) == len(rows):
            ch_bins.append(xbc.astype(np.float16))
    mc = np.stack(ch_bins, axis=1)  # (W, C, 7, 135)
    return rows, xb0, xg0, mc, digest


def _worker(item: dict) -> list[tuple[list[dict], np.ndarray, np.ndarray, np.ndarray | None, dict]]:
    ds = item["ds"]
    _, geom_name = DATASET_META[ds]
    geom = lookup(geom_name) if geom_name else None
    out = []

    if item["kind"] == "bank":
        root, row = Path(item["root"]), item["row"]
        sig_mc = B.load_signal(root, row, channel=None)
        fs = B.rate(row)
        ph = B.phase_revs(root, row, len(sig_mc)) if int(row["varying_speed"]) else None
        rpm = B._num(row["rpm"])
        extra = {
            "damage_mode": str(row.get("damage_mode", "")),
            "severity": str(row.get("severity", "")),
            "load": str(row.get("load", "")),
            "position": str(row.get("position", "")),
            "rpm_nominal": rpm if rpm is not None else np.nan,
        }
        # Arkansas runs at 25/50/75 rpm -> 5s windows resolve low orders
        win_sec = 5.0 if ds == "arkansas" else 1.0
        out.append(_process_record(ds, sig_mc, fs, str(row["unit"]), str(row["condition"]), str(row["rec_id"]),
                                   int(row["label"]), rpm, ph, extra, geom, win_sec=win_sec))
        return out

    if item["kind"] == "cwru":
        sig = np.asarray(np.load(item["path"])["DE"]).squeeze()
        stem = Path(item["path"]).stem
        extra = {"damage_mode": "none" if item["label"] == 0 else "artificial", "severity": "", "load": "", "position": "", "rpm_nominal": item["rpm"]}
        out.append(_process_record(ds, sig, 12000.0, "cwru/rig", str(int(item["rpm"])), stem, item["label"], item["rpm"], None, extra, geom))
        return out

    if item["kind"] == "pu":
        r = item["row"]
        sig = np.asarray(PreparedPUStore(PU_STORE).load(r["code"], r["condition"], int(r["run"]))).squeeze()
        lbl = int(r["universal_label"])
        fs_hz = float(r.get("fs_hz", 12000.0))
        extra = {"damage_mode": str(r.get("damage_mode", "")), "severity": "", "load": "", "position": "", "rpm_nominal": float(r["rpm"])}
        out.append(_process_record(ds, sig, fs_hz, str(r["code"]), str(r["condition"]), f"{r['code']}_{r['condition']}_{r['run']}",
                                   lbl, float(r["rpm"]), None, extra, geom))
        return out

    if item["kind"] == "ldm":
        for rec in pdx.ldm_records(Path("data/paderborn_ldm"), item["bearing"], 0):
            if not np.isfinite(rec.rpm) or rec.rpm < 1000:
                continue
            extra = {"damage_mode": "real", "severity": "", "load": "", "position": "", "rpm_nominal": rec.rpm}
            out.append(_process_record(ds, rec.signal, rec.fs, rec.unit, rec.condition, rec.recording, rec.label, rec.rpm, rec.phase_revs, extra, geom))
        return out

    if item["kind"] == "xjtu":
        for rec in pdx.xjtu_records(Path("data/xjtu_sy"), item["bearing"], 0):
            extra = {"damage_mode": "real", "severity": "", "load": "", "position": "", "rpm_nominal": rec.rpm}
            out.append(_process_record(ds, rec.signal, rec.fs, rec.unit, rec.condition, rec.recording, rec.label, rec.rpm, None, extra, geom))
        return out

    if item["kind"] == "mfpt":
        all_mfpt = list(pdx.mfpt(Path("data/mfpt")))
        rec = all_mfpt[item["idx"]]
        extra = {"damage_mode": "artificial", "severity": "", "load": rec.condition, "position": "", "rpm_nominal": rec.rpm}
        out.append(_process_record(ds, rec.signal, rec.fs, "mfpt/rig", rec.condition, rec.recording, rec.label, rec.rpm, None, extra, geom))
        return out

    if item["kind"] == "seu":
        p = Path(item["path"])
        sig_mc = _load_seu_csv(p)
        lbl, dm = _seu_label(p.stem)
        parts = p.stem.split("_")
        hz = float(parts[1]) if len(parts) >= 2 else 20.0
        rpm = hz * 60.0
        cond = f"{parts[1]}Hz_{parts[2]}V" if len(parts) >= 3 else p.stem
        extra = {"damage_mode": dm, "severity": "", "load": parts[2] if len(parts) >= 3 else "", "position": "", "rpm_nominal": rpm}
        out.append(_process_record(ds, sig_mc, 5120.0, "seu/rig", cond, p.stem, lbl, rpm, None, extra, geom))
        return out

    if item["kind"] == "unsw":
        df = pd.read_parquet(item["path"])
        row = df.iloc[item["idx"]]
        sig = np.asarray(row["signal"], dtype=np.float64)
        fs = float(row["sampling_frequency"])
        rpm = float(row["speed"]) * 60.0
        tnum = int(row["test_number"])
        extra = {"damage_mode": "real", "severity": str(row["defect_size"]), "load": str(row["radial_load"]), "position": "", "rpm_nominal": rpm}
        out.append(_process_record(ds, sig, fs, f"unsw/test{tnum}", f"test{tnum}", f"test{tnum}_{item['idx']:03d}", 2, rpm, None, extra, geom))
        return out

    return out


def build_dataset(ds: str, jobs: int) -> list[dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    meta_path = OUT / f"{ds}_meta.parquet"
    npz_path = OUT / f"{ds}.npz"
    mc_path = OUT / f"{ds}_mc.npz"
    if meta_path.is_file() and npz_path.is_file():
        print(f"[{ds}] already built -> {npz_path}", flush=True)
        return []

    t0 = time.time()
    items = list_items(ds)
    print(f"[{ds}] {len(items)} items queued...", flush=True)

    all_rows, all_xb, all_xg, all_mc, digests = [], [], [], [], []
    with ProcessPoolExecutor(jobs) as ex:
        for res_list in ex.map(_worker, items, chunksize=2):
            for rows, xb, xg, mc, dig in res_list:
                digests.append(dig)
                if len(rows) > 0:
                    all_rows.extend(rows)
                    all_xb.append(xb)
                    all_xg.append(xg)
                    if mc is not None:
                        all_mc.append(mc)

    if not all_rows:
        print(f"[{ds}] WARNING: 0 windows extracted!", flush=True)
        return digests

    df = pd.DataFrame(all_rows)
    xb_arr = np.concatenate(all_xb, axis=0)
    xg_arr = np.concatenate(all_xg, axis=0)

    df.to_parquet(meta_path, index=False)
    np.savez_compressed(npz_path, X_bins=xb_arr, X_geom=xg_arr)
    if all_mc:
        mc_arr = np.concatenate(all_mc, axis=0)
        np.savez_compressed(mc_path, X_bins_mc=mc_arr)

    dt = time.time() - t0
    sz_mb = npz_path.stat().st_size / 1e6
    print(f"[{ds}] {len(df)} windows, shape={xb_arr.shape}, {sz_mb:.1f} MB in {dt:.1f}s", flush=True)
    return digests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=ALL_DATASETS)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()

    all_digests = []
    for ds in a.datasets:
        all_digests.extend(build_dataset(ds, a.jobs))

    if all_digests:
        hpath = OUT / "hashes.csv"
        prev = pd.read_csv(hpath) if hpath.is_file() else pd.DataFrame()
        new_df = pd.DataFrame(all_digests)
        if len(prev):
            prev = prev[~prev["dataset"].isin(new_df["dataset"].unique())]
        comb = pd.concat([prev, new_df], ignore_index=True)
        comb.to_csv(hpath, index=False)
        dup_full = comb[comb.duplicated("sha256", keep=False)]
        dup_head = comb[comb.duplicated("sha256_head5s", keep=False)]
        print(f"Hash audit: {len(comb)} records, {len(dup_full)} full dups, {len(dup_head)} head5s dups")
        if len(dup_full) or len(dup_head):
            pd.concat([dup_full.assign(kind="full"), dup_head.assign(kind="head5s")]).to_csv(OUT / "duplicates.csv", index=False)


if __name__ == "__main__":
    main()
