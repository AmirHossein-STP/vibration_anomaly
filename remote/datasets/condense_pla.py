"""Army Engineering University (PLA) mixed bearing/gearbox set -> Phase 4 bank.

Source: Mendeley yrms2v89p7 v1. 64 CSV (';' separated: Time(s);CH 1;CH 2;CH 3),
16 kHz, 30 s. Names <state>_<speed>.csv, speed 1200/1800/2400 rpm or the sweep
200-2400-200. State tokens joined by '+': bearing BF (ball), CF (cage), IF, OF;
gear faults (eccentric gear, gear surface wear, gear tooth break) are kept with
the bearing label 0 and other_fault set; the protocol leaves them out. The
description does not say which channel sits on the test bearing: all three
are kept. Normal_* and normal_* are two healthy recordings per speed.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from bank import Bank, common_args, jobs_arg, write_record

FS_RAW = 16000
BEARING = {"BF": 3, "CF": 4, "IF": 1, "OF": 2}


def parse(stem: str) -> tuple[int, str, str, str]:
    state, speed = stem.rsplit("_", 1)
    toks = [t.strip() for t in state.split("+")]
    bear = [t for t in toks if t in BEARING]
    other = [t for t in toks if t not in BEARING and t.lower() != "normal"]
    if len(bear) == 0:
        label = 0
    elif len(bear) == 1:
        label = BEARING[bear[0]]
    else:
        label = 5                                   # IF+OF: combined
    return label, "+".join(bear) or "healthy", "+".join(other), speed


def job(path: Path, out: Path) -> list[dict]:
    label, fault, other, speed = parse(path.stem)
    df = pd.read_csv(path, sep=";", usecols=[1, 2, 3])
    x = df.to_numpy(dtype=np.float64)
    varying = "-" in speed
    rpm = None if varying else int(speed)
    rec = re.sub(r"[^A-Za-z0-9_.+-]", "-", path.stem)
    row = {"source_file": path.name, "dataset": "pla", "lab": "pla", "rig": "pla", "unit": "pla/rig",
           "bearing_id": f"pla/{fault}", "bearing_model": "NU205 [?]", "condition": speed,
           "rpm": rpm or "", "rpm_min": 200 if varying else rpm, "rpm_max": 2400 if varying else rpm,
           "varying_speed": int(varying), "label": label, "fault_raw": path.stem.rsplit("_", 1)[0],
           "damage_mode": "artificial", "other_fault": other,
           "repeat": 2 if path.stem.startswith("normal") else 1}
    return [write_record(out, rec, x, FS_RAW, row, ["CH1", "CH2", "CH3"])]


def main() -> None:
    a = common_args(__doc__).parse_args()
    Bank(a.out, "pla", {"lab": "Army Engineering University of PLA", "geometry": "unknown (geometry-free only)",
                        "channel_note": "which CH is on the test bearing is undocumented"}).run(
        sorted(a.raw_dir.rglob("*.csv")), job, jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
