"""Universidad Politecnica de Madrid spherical roller bearing sets (FAG
22205E1KC3) -> Phase 4 bank. Used for upm_a (Zenodo 3898941: rolling element
F0-F4 x 200/350/500 rpm x 3 replicas), upm_b (5084404: outer race + rolling
element combined, same design) and upm_c (8241763: isolated OR/IR/RE at 500 rpm).

Each .mat holds Fs (40 kHz) and Rod_1..Rod_3; Rod_1 is the bearing with the
induced fault (READ_ME). Names NN_<rpm>_S1_<comp>_F<level>_R<replica>.mat;
F0 is the healthy state. Load 1.4 kN (a, b) / 400 kg (c).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import scipy.io as sio

from bank import Bank, common_args, dataset_name, jobs_arg, write_record

NAME = re.compile(r"^(?P<no>\d+)_(?P<rpm>\d+)_S1_(?P<comp>[A-Z]+)_F(?P<f>\d)_R(?P<r>\d)\.mat$")
COMP = {"RE": 3, "OR": 2, "IR": 1, "ORRE": 7, "EE": 0}


class Job:
    def __init__(self, dataset: str):
        self.dataset = dataset

    def __call__(self, path: Path, out: Path) -> list[dict]:
        m = NAME.match(path.name)
        if not m:
            print(f"  skip {path.name}", flush=True)
            return []
        d = sio.loadmat(path, variable_names=["Fs", "Rod_1"])
        fs = float(np.asarray(d["Fs"]).ravel()[0])
        x = d["Rod_1"].ravel()
        f, comp, rpm = int(m["f"]), m["comp"], int(m["rpm"])
        label = 0 if f == 0 else COMP[comp]
        load = "1.4 kN" if self.dataset != "upm_c" else "400 kg"
        row = {"source_file": path.name, "dataset": self.dataset, "lab": "upm", "rig": "upm",
               "unit": f"{self.dataset}/rig", "bearing_id": f"{self.dataset}/{comp}",
               "bearing_model": "FAG 22205E1KC3", "condition": f"{rpm}rpm", "rpm": rpm, "varying_speed": 0,
               "load": load, "label": label, "fault_raw": f"{comp}_F{f}", "severity": f, "damage_mode": "artificial",
               "repeat": int(m["r"])}
        return [write_record(out, path.stem, x, fs, row, ["Rod_1"])]


def main() -> None:
    a = common_args(__doc__).parse_args()
    ds = dataset_name(a.raw_dir)
    Bank(a.out, ds, {"lab": "Universidad Politecnica de Madrid", "geometry": "FAG 22205E1KC3 [catalogue]"}).run(
        sorted(a.raw_dir.rglob("*.mat")), Job(ds), jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
