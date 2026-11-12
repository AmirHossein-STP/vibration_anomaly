"""JNU (Jiangnan University) bearing set -> Phase 4 bank (bank.py).

Source: GitHub ClarkGableWang/JNU-Bearing-Dataset, 12 CSV, one column, 50 kHz,
vertical accelerometer (PCB MA352A60). Names: <state><rpm>[_3]_2.csv with state
n (normal), ib (inner), ob (outer), tb (roller); wire-cut 0.3 x 0.05 mm dents
(readme.md). One bearing per state, so the unit is the rig.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from bank import Bank, common_args, jobs_arg, write_record

FS_RAW = 50000
NAME = re.compile(r"^(?P<s>n|ib|ob|tb)(?P<rpm>\d+)(?:_\d+)?_\d+\.csv$")
LABEL = {"n": 0, "ib": 1, "ob": 2, "tb": 3}


def job(path: Path, out: Path) -> list[dict]:
    m = NAME.match(path.name)
    if not m:
        print(f"  skip {path.name}", flush=True)
        return []
    x = np.loadtxt(path, dtype=np.float64)
    s, rpm = m["s"], int(m["rpm"])
    row = {"source_file": path.name, "dataset": "jnu", "lab": "jnu", "rig": "jnu", "unit": "jnu/rig",
           "bearing_id": f"jnu/{s}", "bearing_model": "N205/NU205 [?]", "condition": f"{rpm}rpm", "rpm": rpm,
           "varying_speed": 0, "label": LABEL[s], "fault_raw": s, "damage_mode": "artificial"}
    return [write_record(out, path.stem, x, FS_RAW, row, ["vertical"])]


def main() -> None:
    a = common_args(__doc__).parse_args()
    files = sorted(a.raw_dir.rglob("*.csv"))
    Bank(a.out, "jnu", {"lab": "Jiangnan University", "geometry": "unknown (geometry-free only)"}).run(
        files, job, jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
