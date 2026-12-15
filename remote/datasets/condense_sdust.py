"""SDUST (Shandong University of Science and Technology) bearing set -> Phase 4 bank.

Source: GitHub JRWang-SDUST/SDUST-Dataset, folder 轴承数据集 only (the gearbox
set is not taken). 6205 bearing (9 balls, 7.938 mm; Table 1 of the PDF).
Files "<state> <speed> <load>.mat": state NC (normal), IF/OF/RF (inner / outer /
rolling element) with 0.2/0.4/0.6 mm; speed 1000...3000 rpm constant, or
a~b for "random variation between a and b rpm"; load 0/20/40/60 N (PDF §3);
an optional trailing number is a repeat (mostly NC runs under varying speed).
Signal.y_values.values is (n, 6): two triaxial accelerometers (Test.Lab names
zcjshang:+Z/+Y/+X, zcjxia:+Z/+Y/+X), 25.6 kHz, 41 s; the PDF does not say
which axis is radial. Kept: +Z and +Y of the 'zcjxia' sensor.
Each state is one bearing, so the unit is the rig.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import scipy.io as sio

from bank import Bank, common_args, jobs_arg, write_record

NAME = re.compile(r"^(?P<s>NC|IF|OF|RF)(?P<sev>[\d.]*)\s+(?P<speed>\d+(?:[~-]\d+)?)\s+(?P<load>\d+)(?:\s+(?P<rep>\d+))?\.mat$")
LABEL = {"NC": 0, "IF": 1, "OF": 2, "RF": 3}
KEEP = ["zcjxia:+Z", "zcjxia:+Y"]
ALL_CHANNELS = ["zcjshang:+Z", "zcjshang:+Y", "zcjshang:+X", "zcjxia:+Z", "zcjxia:+Y", "zcjxia:+X"]


class Job:
    """Condense one SDUST .mat file with either the 2 default channels or all 6 channels."""

    def __init__(self, all_channels: bool = False) -> None:
        self.keep = ALL_CHANNELS if all_channels else KEEP

    def __call__(self, path: Path, out: Path) -> list[dict]:
        m = NAME.match(path.name)
        if not m:
            print(f"  skip {path.name}", flush=True)
            return []
        S = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["Signal"]
        labels = [str(s) for s in S.function_record.primary_channel.label]
        cols = [labels.index(k) for k in self.keep]
        x = np.asarray(S.y_values.values)[:, cols]
        fs = 1.0 / float(S.x_values.increment)
        sp = m["speed"].replace("-", "~")     # OF0.6 writes 1000-2000 for 1000~2000
        varying = "~" in sp
        lo, hi = (int(v) for v in sp.split("~")) if varying else (int(sp), int(sp))
        s = m["s"]
        rep = m["rep"]
        rec = f"{s}{m['sev']}_{sp.replace('~', '-')}_{m['load']}" + (f"_r{rep}" if rep is not None else "")
        row = {"source_file": path.name, "dataset": "sdust", "lab": "sdust", "rig": "sdust", "unit": "sdust/rig",
               "bearing_id": f"sdust/{s}{m['sev']}", "bearing_model": "6205", "condition": f"{sp}rpm_{m['load']}N",
               "rpm": "" if varying else lo, "rpm_min": lo, "rpm_max": hi, "varying_speed": int(varying),
               "load": int(m["load"]), "load_unit": "N", "label": LABEL[s], "fault_raw": s,
               "severity": m["sev"] or 0, "damage_mode": "artificial", "repeat": rep or ""}
        return [write_record(out, rec, x, fs, row, self.keep)]


def main() -> None:
    p = common_args(__doc__)
    p.add_argument("--all-channels", action="store_true", help="Keep all 6 triaxial channels instead of zcjxia:+Z/+Y only")
    a = p.parse_args()
    allmat = sorted(a.raw_dir.rglob("*.mat"))
    bad = [p.name for p in allmat if not NAME.match(p.name)]
    if bad:
        raise SystemExit(f"sdust: {len(bad)} file names not understood (fix NAME, nothing written): {bad[:10]}")
    files = allmat
    Bank(a.out, "sdust", {"lab": "SDUST", "geometry": "6205: Z=9, d=7.938 mm (PDF Table 1)"}).run(
        files, Job(all_channels=a.all_channels), jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
