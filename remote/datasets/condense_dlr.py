"""DLR axial-loaded ball bearing spall set -> Phase 4 bank.

Source: Mendeley chwhh9n3bf v2. 28 .mat, variable y_ini (one axial-load
accelerometer on the outer race, radial axis), 25.6 kHz, 30 s. Names
N<load kN>k_<rpm>_<spall width mm>_<inner|outer>.mat; width 0.0 is healthy.
"""
from __future__ import annotations

import re
from pathlib import Path

import scipy.io as sio

from bank import Bank, common_args, jobs_arg, write_record

FS_RAW = 25600
NAME = re.compile(r"^N(?P<load>[\d.]+)k_(?P<rpm>\d+)_(?P<w>[\d.]+)(?:_(?P<loc>inner|outer))?\.mat$")


def job(path: Path, out: Path) -> list[dict]:
    m = NAME.match(path.name)
    if not m:
        print(f"  skip {path.name}", flush=True)
        return []
    x = sio.loadmat(path)["y_ini"].ravel()
    w, loc = float(m["w"]), m["loc"] or ""
    label = 0 if w == 0 else {"inner": 1, "outer": 2}[loc]
    rpm, load = int(m["rpm"]), float(m["load"])
    row = {"source_file": path.name, "dataset": "dlr", "lab": "dlr", "rig": "dlr", "unit": "dlr/rig",
           "bearing_id": "dlr/healthy" if label == 0 else f"dlr/{loc}{w}", "bearing_model": "QJ212 [?]",
           "condition": f"{rpm}rpm_{load:g}kN", "rpm": rpm, "varying_speed": 0, "load": load, "load_unit": "kN axial",
           "label": label, "fault_raw": loc or "healthy", "severity": w, "damage_mode": "artificial"}
    return [write_record(out, path.stem.replace(".", "p"), x, FS_RAW, row, ["radial"])]


def main() -> None:
    a = common_args(__doc__).parse_args()
    Bank(a.out, "dlr", {"lab": "DLR", "geometry": "unknown (geometry-free only)"}).run(
        sorted(a.raw_dir.rglob("*.mat")), job, jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
