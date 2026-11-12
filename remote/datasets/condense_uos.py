"""University of Seoul multi-domain set (three subsets, one per bearing type)
-> Phase 4 bank. Used for uos_a (MOCHU 6204), uos_b (N204/NJ204 cylindrical
roller) and uos_c (NTN 30204 tapered).

Source: Mendeley 53vtnjy6c6 / 7trwzz77xh / 2cygy6y4rk. Names
{rotor}_{bearing}_{fs kHz}_{model}_{rpm}.mat, field Data (g), 1 280 000 samples.
Rotor H healthy, M1-3 misalignment, U1-3 unbalance, L looseness (other_fault);
bearing H, B (ball), IR, OR. The same signal length at 8 and 16 kHz means 160 s
and 80 s acquisitions; only the 16 kHz files are kept (one rate per condition,
no near-duplicates). The precomputed spectrograms are dropped.
"""
from __future__ import annotations

import re
from pathlib import Path

import scipy.io as sio

from bank import Bank, common_args, dataset_name, jobs_arg, write_record

NAME = re.compile(r"^(?P<rot>H|L|M\d|U\d)_(?P<b>H|B|IR|OR)_(?P<fs>8|16)_(?P<model>\w+?)_(?P<rpm>\d+)\.mat$")
LABEL = {"H": 0, "B": 3, "IR": 1, "OR": 2}


def job(path: Path, out: Path, dataset: str) -> list[dict]:
    m = NAME.match(path.name)
    if not m or m["fs"] != "16":
        return []
    x = sio.loadmat(path, variable_names=["Data"])["Data"].ravel()
    rpm, rot = int(m["rpm"]), m["rot"]
    row = {"source_file": path.name, "dataset": dataset, "lab": "uos", "rig": "uos", "unit": f"{dataset}/rig",
           "bearing_id": f"{dataset}/{m['model']}/{m['b']}", "bearing_model": m["model"], "condition": f"{rpm}rpm",
           "rpm": rpm, "varying_speed": 0, "label": LABEL[m["b"]], "fault_raw": m["b"], "damage_mode": "artificial",
           "other_fault": "" if rot == "H" else rot}
    return [write_record(out, path.stem, x, 16000, row, ["vib"])]


class Job:
    def __init__(self, dataset: str):
        self.dataset = dataset

    def __call__(self, path: Path, out: Path) -> list[dict]:
        return job(path, out, self.dataset)


def main() -> None:
    a = common_args(__doc__).parse_args()
    ds = dataset_name(a.raw_dir)
    files = [p for p in sorted(a.raw_dir.rglob("*.mat")) if (m := NAME.match(p.name)) and m["fs"] == "16"]
    Bank(a.out, ds, {"lab": "University of Seoul", "geometry": "catalogue (bearings.py) where entered",
                     "kept": "16 kHz files only"}).run(files, Job(ds), jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
