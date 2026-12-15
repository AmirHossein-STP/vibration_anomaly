"""Condense University of Arkansas Single and Double Fault Rotary Machine dataset.

Figshare 22693120: 3 zip files (Fault data split 25/50/75.zip), 975 CSVs each
(39 scenarios x 25 trials), 10 s at 6400 Hz, 8 accelerometer channels (g) +
tachometer (V). Keeps all 8 accelerometer channels at native 6400 Hz (p4bank-2).
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from bank import Bank, common_args, jobs_arg, write_record

FS_RAW = 6400
CHANNELS = ["Motor", "B1_Z", "B1_Y", "B1_X", "B2_Z", "B2_Y", "B2_X", "Gearbox"]
USECOLS = [3, 5, 7, 9, 11, 13, 15, 17]
MEMBER_RE = re.compile(r"Fault data split (\d+)/(.+?) Trial (\d+)\.csv$", re.IGNORECASE)


def _label_for(scenario: str) -> int:
    s = scenario.lower()
    if s == "no fault":
        return 0
    has_inner = "inner" in s
    has_outer = "outer" in s
    has_ball = "ball" in s
    has_combo = "combination" in s or "combintion" in s
    has_shaft = "shaft" in s
    kinds = sum([has_inner, has_outer, has_ball])
    if has_combo or has_shaft or kinds > 1 or ("&" in s):
        return 4
    if has_inner:
        return 1
    if has_outer:
        return 2
    if has_ball:
        return 3
    return 4


def job(item: tuple[str, str], out: Path) -> list[dict]:
    zpath, member = item
    m = MEMBER_RE.match(member)
    if not m:
        return []
    rpm = int(m.group(1))
    scenario = m.group(2).strip()
    trial = int(m.group(3))
    with zipfile.ZipFile(zpath) as z:
        df = pd.read_csv(io.BytesIO(z.read(member)), skiprows=4, header=None, usecols=USECOLS, dtype=np.float64)
    x = df.to_numpy(dtype=np.float64)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", scenario).strip("_")
    rec = f"rpm{rpm}_{slug}_t{trial:02d}"
    row = {
        "source_file": member,
        "dataset": "arkansas",
        "lab": "uark",
        "rig": "arkansas_rotary",
        "unit": "arkansas/rig",
        "bearing_id": "arkansas/B1-B2",
        "bearing_model": "rotary_simulator",
        "condition": f"{rpm}rpm",
        "rpm": rpm,
        "varying_speed": 0,
        "load": 0,
        "load_unit": "none",
        "label": _label_for(scenario),
        "fault_raw": scenario,
        "severity": 0,
        "damage_mode": "artificial",
        "repeat": trial,
    }
    return [write_record(out, rec, x, FS_RAW, row, CHANNELS)]


def main() -> None:
    a = common_args(__doc__).parse_args()
    items = []
    for zp in sorted(a.raw_dir.rglob("*.zip")):
        with zipfile.ZipFile(zp) as z:
            for n in sorted(z.namelist()):
                if MEMBER_RE.match(n):
                    items.append((str(zp), n))
    print(f"arkansas: {len(items)} csv records found", flush=True)
    Bank(a.out, "arkansas", {
        "lab": "University of Arkansas (Jensen 2023)",
        "fs_raw": FS_RAW,
        "channels": CHANNELS,
    }).run(items, job, jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
