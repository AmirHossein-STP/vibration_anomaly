"""MAFAULDA (UFRJ machinery fault database, SpectraQuest ABVT) -> Phase 4 bank.
Bearing parts only: normal.zip, underhang.zip, overhang.zip.

Each CSV: 250 000 rows (50 kHz, 5 s), 8 columns: tachometer; underhang
accelerometer axial / radial / tangential; overhang axial / radial / tangential;
microphone (database description). Folders: normal/<f>.csv;
{underhang,overhang}/{ball_fault,cage_fault,outer_race}/<mass>g/<f>.csv, f = shaft
frequency in Hz, mass = imbalance mass added to make the fault visible
(other_fault when > 0). One defective bearing per fault class and position:
fault class = one bearing (notes/32 confound); unit = the rig position.
Kept: both radial channels and the revolution times from the tachometer.
Bearing: 8 balls, d 7.145 mm, D 28.519 mm (BPFO 2.998, BPFI 5.002 x shaft).
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from bank import Bank, common_args, jobs_arg, rev_times_from_pulses, write_record

FS_RAW = 50000
MEMBER = re.compile(r"^(?:normal/(?P<f0>[\d.]+)\.csv|(?P<pos>underhang|overhang)/(?P<fault>ball_fault|cage_fault|outer_race)/"
                    r"(?P<mass>\d+)g/(?P<f>[\d.]+)\.csv)$")
LABEL = {"ball_fault": 3, "cage_fault": 4, "outer_race": 2}


def job(item: tuple[str, str], out: Path) -> list[dict]:
    zpath, member = item
    m = MEMBER.match(member)
    with zipfile.ZipFile(zpath) as z:
        a = pd.read_csv(io.BytesIO(z.read(member)), header=None).to_numpy(dtype=np.float64)
    revs = rev_times_from_pulses(a[:, 0], FS_RAW)
    x = a[:, [2, 5]]
    if m["f0"]:
        f, pos, fault, mass, label = float(m["f0"]), "", "normal", 0, 0
    else:
        f, pos, fault, mass = float(m["f"]), m["pos"], m["fault"], int(m["mass"])
        label = LABEL[fault]
    rec = member[:-4].replace("/", "_").replace(".", "p")
    row = {"source_file": member, "dataset": "mafaulda", "lab": "ufrj", "rig": "mafaulda", "unit": "mafaulda/rig",
           "bearing_id": f"mafaulda/{pos or 'both'}/{fault}", "bearing_model": "ABVT 8 balls d7.145 D28.519",
           "condition": f"{f:.1f}Hz", "rpm": round(f * 60, 1), "varying_speed": 0, "label": label, "fault_raw": fault,
           "damage_mode": "artificial", "other_fault": f"imbalance{mass}g" if mass else "", "position": pos,
           "note": "rpm from file name; revs from tachometer"}
    return [write_record(out, rec, x, FS_RAW, row, ["underhang_radial", "overhang_radial"], revs)]


def main() -> None:
    a = common_args(__doc__).parse_args()
    items = []
    for zp in sorted(a.raw_dir.glob("*.zip")):
        with zipfile.ZipFile(zp) as z:
            items += [(str(zp), n) for n in z.namelist() if MEMBER.match(n)]
    Bank(a.out, "mafaulda", {"lab": "UFRJ", "geometry": "Z=8, d=7.145 mm, D=28.519 mm (rig maker)"}).run(
        items, job, jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
