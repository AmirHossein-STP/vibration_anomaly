"""Reader for the Phase 4 data bank (format p4bank-1, written by
remote/datasets/bank.py; staged by `box stage <name>` to data/<name>).

    records(root)                 -> DataFrame of records.csv
    recordings(root, channel=0)   -> Recording per row (signal float32 at 12 kHz,
                                     phase_revs from revs/ when present)

Labels are the universal codes of public_datasets (0 healthy, 1 inner, 2 outer,
3 ball/roller, 4 cage, 5 combined, 6 inner+ball, 7 outer+ball). Rows with a
non-empty `other_fault` (gear, rotor or added-mass faults) are kept in the
table; `recordings` skips them unless include_other=True (notes/33 §2).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from domain_adaptation.data.public_datasets import Recording

FORMATS = ("p4bank-1", "p4bank-2")   # 2: each record at its native rate (notes/40)
FS = 12000


def info(root: Path) -> dict:
    meta = json.loads((Path(root) / "bank.json").read_text())
    if meta.get("format") not in FORMATS:
        raise ValueError(f"{root}: format {meta.get('format')!r}, expected one of {FORMATS}")
    return meta


def records(root: Path) -> pd.DataFrame:
    info(root)
    df = pd.read_csv(Path(root) / "records.csv", keep_default_na=False, dtype={"rec_id": str})
    return df


def rate(row) -> float:
    """Sample rate of a record: its own `fs` column (p4bank-2), else 12 kHz (p4bank-1)."""
    v = row.get("fs", "") if hasattr(row, "get") else ""
    try:
        return float(v) if str(v) not in ("", "nan") else float(FS)
    except (TypeError, ValueError):
        return float(FS)


def load_signal(root: Path, row, channel: int | None = 0) -> np.ndarray:
    q = np.load(Path(root) / "sig" / f"{row['rec_id']}.npy", mmap_mode="r", allow_pickle=False)
    scale = np.array([float(s) for s in str(row["scale"]).split(";")], dtype=np.float64)
    if channel is None:
        return (np.asarray(q, dtype=np.float64) * scale).astype(np.float32)
    return (np.asarray(q[:, channel], dtype=np.float64) * scale[channel]).astype(np.float32)


def phase_revs(root: Path, row, n: int) -> np.ndarray | None:
    """Shaft phase (revolutions) at each 12 kHz sample, by linear interpolation
    between measured revolution times; None when the record has no revs."""
    if not int(row.get("has_revs", 0) or 0):
        return None
    t_rev = np.load(Path(root) / "revs" / f"{row['rec_id']}.npy", allow_pickle=False)
    t = np.arange(n) / rate(row)
    ph = np.interp(t, t_rev, np.arange(len(t_rev), dtype=np.float64))
    # outside the first/last pulse: extrapolate at the local speed
    if len(t_rev) > 1:
        r0 = 1.0 / (t_rev[1] - t_rev[0])
        r1 = 1.0 / (t_rev[-1] - t_rev[-2])
        lo, hi = t < t_rev[0], t > t_rev[-1]
        ph[lo] = (t[lo] - t_rev[0]) * r0
        ph[hi] = len(t_rev) - 1 + (t[hi] - t_rev[-1]) * r1
    return ph


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def recordings(root: Path, channel: int = 0, include_other: bool = False,
               only: str | None = None) -> Iterator[Recording]:
    root = Path(root)
    df = records(root)
    if not include_other:
        df = df[df["other_fault"].astype(str) == ""]
    if only is not None:
        df = df[df["rec_id"].str.contains(only, regex=False)]
    for _, r in df.iterrows():
        x = load_signal(root, r, channel)
        ph = phase_revs(root, r, len(x)) if int(r["varying_speed"] or 0) else None
        meta = {k: r[k] for k in ("lab", "rig", "bearing_id", "bearing_model", "load", "load_unit", "severity",
                                  "damage_mode", "other_fault", "position", "repeat", "rpm_min", "rpm_max")}
        meta["channel"] = str(r["channels"]).split(";")[channel]
        yield Recording(dataset=r["dataset"], unit=r["unit"], condition=str(r["condition"]), recording=r["rec_id"],
                        label=int(r["label"]), state="healthy" if int(r["label"]) == 0 else "faulty", fs=rate(r),
                        signal=x, rpm=_num(r["rpm"]), phase_revs=ph, meta=meta)
