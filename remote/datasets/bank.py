"""Phase 4 data bank: the one on-vault format for every dataset added in WP20
(notes/32 §4, notes/33). Each `condense_<name>.py` parses its publisher's
layout and hands records to `Bank`; everything after that is shared.

On the vault, <dataset>/<version>/condensed/ holds:
    bank.json        format, sample rate, dataset-level facts (geometry source, licence...)
    records.csv      one row per recording (COLUMNS below)
    sig/<rec>.npy    int16 (n, channels) at 12 kHz; volts/g = code * scale[c]
    revs/<rec>.npy   float64 times (s) of successive shaft revolutions, where a
                     tachometer, keyphasor or encoder exists; absent otherwise

Why this shape: every analysis here runs at 12 kHz (wp5_cache.to_12k), and
int16 with a per-channel scale keeps ~90 dB of range, so 125 GB of publisher
files fit in a few GB. The resampler is the same polyphase filter as
domain_adaptation.data.transforms.resample_to_rate, so a later to_12k is a no-op.

Nothing here reads labels for scoring: labels come from file names and
documentation only, and are written as given (notes/33 §3).
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.signal import resample_poly

FS = 12000
FORMAT = "p4bank-1"
OUT_FS: int | None = FS     # None = keep each record's native rate (format p4bank-2, notes/40)


def configure(fs_out) -> None:
    """--fs-out: an integer rate, or 'native' (p4bank-2: no resampling, int16 only)."""
    global OUT_FS
    OUT_FS = None if str(fs_out) == "native" else int(fs_out)
COLUMNS = [
    "rec_id", "source_file", "dataset", "lab", "rig", "unit", "bearing_id", "bearing_model", "condition",
    "rpm", "rpm_min", "rpm_max", "varying_speed", "load", "load_unit", "label", "fault_raw", "severity",
    "damage_mode", "other_fault", "position", "repeat", "channels", "fs_raw", "fs", "n", "duration_s",
    "has_revs", "scale", "note",
]


def to_bank_rate(x: np.ndarray, fs: float) -> np.ndarray:
    """(n, c) float -> (m, c) float64 at 12 kHz, polyphase, as resample_to_rate."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    target = int(round(fs)) if OUT_FS is None else OUT_FS
    if int(round(fs)) == target:
        return x
    r = Fraction(target, int(round(fs))).limit_denominator(1000)
    return resample_poly(x, r.numerator, r.denominator, axis=0)


def quantise(x: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Per-channel int16 with the peak at 32767 (no clipping by construction)."""
    peak = np.max(np.abs(x), axis=0)
    scale = np.where(peak > 0, peak / 32767.0, 1.0)
    q = np.rint(x / scale).astype(np.int16)
    return q, [float(s) for s in scale]


def rev_times_from_pulses(p: np.ndarray, fs: float, min_gap_s: float = 0.004) -> np.ndarray:
    """Times (s) of a once-per-revolution pulse train (tacho / keyphasor),
    whichever polarity the pulse has. Crossings of the mid level between the
    1st and 99th percentiles, debounced by min_gap_s, refined by linear
    interpolation between samples."""
    p = np.asarray(p, dtype=np.float64).ravel()
    lo, hi = np.percentile(p, [1, 99])
    med = np.median(p)
    sgn = 1.0 if (hi - med) > (med - lo) else -1.0     # pulses go away from the resting level
    y = sgn * (p - (lo + hi) / 2)
    idx = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    if idx.size == 0:
        return np.empty(0)
    keep = [idx[0]]
    gap = int(min_gap_s * fs)
    for i in idx[1:]:
        if i - keep[-1] > gap:
            keep.append(i)
    i = np.asarray(keep)
    frac = -y[i] / (y[i + 1] - y[i])
    t = (i + frac) / fs
    return drop_spurious_pulses(t)


def drop_spurious_pulses(t: np.ndarray, ratio: float = 0.5, half: int = 5) -> np.ndarray:
    """Remove pulses that make a revolution shorter than `ratio` x the median
    of the neighbouring revolutions (a glitch, not a speed change: shaft
    speed cannot double within one revolution)."""
    t = np.asarray(t, dtype=np.float64)
    while len(t) > 3:
        d = np.diff(t)
        med = np.array([np.median(d[max(0, k - half): k + half + 1]) for k in range(len(d))])
        bad = np.flatnonzero(d < ratio * med)
        if bad.size == 0:
            break
        k = bad[0]
        # drop whichever end of the short gap leaves the more regular spacing
        drop = k + 1 if k + 2 >= len(t) or k == 0 or (t[k + 2] - t[k]) <= 1.5 * med[k] else k
        t = np.delete(t, drop)
    return t


class Bank:
    """Collects records from a condenser; `run` parallelises over source items."""

    def __init__(self, out: Path, dataset: str, info: dict):
        self.out = Path(out)
        self.dataset = dataset
        self.info = info
        (self.out / "sig").mkdir(parents=True, exist_ok=True)
        (self.out / "revs").mkdir(parents=True, exist_ok=True)

    def run(self, items: Iterable, job: Callable[[object, Path], list[dict]], jobs: int = 1) -> list[dict]:
        items = list(items)
        rows: list[dict] = []
        if jobs <= 1:
            for it in items:
                rows += job(it, self.out)
        else:
            with ProcessPoolExecutor(max_workers=jobs) as ex:
                for r in ex.map(job, items, [self.out] * len(items), chunksize=1):
                    rows += r
        self.finish(rows)
        return rows

    def finish(self, rows: list[dict]) -> None:
        import pandas as pd
        ids = [r["rec_id"] for r in rows]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise SystemExit(f"duplicate rec_ids: {sorted(dup)[:5]}")
        df = pd.DataFrame(rows)
        for c in COLUMNS:
            if c not in df:
                df[c] = ""
        df = df[COLUMNS].sort_values("rec_id")
        df.to_csv(self.out / "records.csv", index=False)
        if not any((self.out / "revs").iterdir()):
            (self.out / "revs").rmdir()
        meta = {"format": FORMAT if OUT_FS is not None else "p4bank-2",
                "fs_hz": OUT_FS if OUT_FS is not None else "native", "dataset": self.dataset, "records": len(df),
                "hours": round(float(df["duration_s"].sum()) / 3600, 3), **self.info}
        (self.out / "bank.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"{self.dataset}: {len(df)} records, {meta['hours']} h at 12 kHz -> {self.out}", flush=True)


def write_record(out: Path, rec_id: str, x: np.ndarray, fs: float, row: dict,
                 channels: list[str], rev_times: np.ndarray | None = None) -> dict:
    """Resample, quantise and store one recording; return its records.csv row."""
    if "/" in rec_id or rec_id.startswith("."):
        raise ValueError(f"bad rec_id {rec_id!r}")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if not np.all(np.isfinite(x)):
        bad = int((~np.isfinite(x)).sum())
        x = np.nan_to_num(x)
        row["note"] = (row.get("note", "") + f" {bad} non-finite samples set to 0").strip()
    y = to_bank_rate(x, fs)
    q, scale = quantise(y)
    np.save(out / "sig" / f"{rec_id}.npy", q, allow_pickle=False)
    has_revs = rev_times is not None and len(rev_times) > 2
    if has_revs:
        np.save(out / "revs" / f"{rec_id}.npy", np.asarray(rev_times, dtype=np.float64), allow_pickle=False)
        rpm_inst = 60.0 / np.diff(rev_times)
        row.setdefault("rpm_min", float(np.percentile(rpm_inst, 1)))
        row.setdefault("rpm_max", float(np.percentile(rpm_inst, 99)))
        if not row.get("rpm"):
            row["rpm"] = float(np.median(rpm_inst))
    fs_out = float(fs) if OUT_FS is None else float(OUT_FS)
    row.update({"rec_id": rec_id, "channels": ";".join(channels), "fs_raw": float(fs), "fs": fs_out,
                "n": int(q.shape[0]), "duration_s": round(q.shape[0] / fs_out, 3), "has_revs": int(has_revs),
                "scale": ";".join(f"{s:.9g}" for s in scale)})
    return row


def dataset_name(raw_dir: Path) -> str:
    """fetch.py stages raw files at <scratch>/<name>/<version>/raw."""
    name = Path(raw_dir).resolve().parent.parent.name
    return name[:-3] if name.endswith("_hr") else name      # native-rate copies keep the set's name


def jobs_arg(v: int | None) -> int:
    return max(1, v or (os.cpu_count() or 2) - 1)


class _Parser:
    """argparse wrapper: --fs-out is applied (configure) as soon as arguments are parsed,
    before any worker process forks."""

    def __init__(self, ap):
        self.ap = ap

    def add_argument(self, *a, **k):
        return self.ap.add_argument(*a, **k)

    def parse_args(self, *a, **k):
        ns = self.ap.parse_args(*a, **k)
        configure(ns.fs_out)
        return ns


def common_args(doc: str):
    import argparse
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--src", help="unused; uniform condenser interface")
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--fs-out", default=str(FS), help="output rate in Hz, or 'native' (p4bank-2)")
    return _Parser(ap)
