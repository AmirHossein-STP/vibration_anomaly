"""Politecnico di Torino DIRG high-speed roller bearing set -> Phase 4 bank.

Source: Zenodo 3559553, VariableSpeedAndLoad.zip (the endurance test is not
taken). Members CnA_fff_vvv_m.mat, one matrix (512000 x 6), m/s^2, 51.2 kHz, 10 s
("Description and analysis of open access data", §3.1): n = 0 healthy, 1-3 inner
ring indentation 450/250/150 um, 4-6 roller indentation 450/250/150 um; fff =
nominal shaft speed in Hz (actual is lower, more so under load: open-loop
inverter, §2.1); vvv = load-cell output in mV (0.499 mV/N); m = repeat.
Channels 1-3 = accelerometer A1 on the support of the test bearing B1 (axial x,
radial y, radial z); 4-6 = A2 at B2. Kept: A1 radial y and z.
Bearings B1/B3: 10 rollers, d 9.0 mm, D 40.5 mm, contact 0 deg (Table 1).
Each damaged state is a different bearing in position B1, so the unit is the rig.
Archive members are read in memory; nothing is extracted to disk.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import scipy.io as sio

from bank import Bank, common_args, jobs_arg, write_record

FS_RAW = 51200
NAME = re.compile(r"^C(?P<n>\d)A_(?P<f>\d+)_(?P<v>\d+)_(?P<m>\d)\.mat$")
SEVERITY = {1: 450, 2: 250, 3: 150, 4: 450, 5: 250, 6: 150}


def job(item: tuple[str, str], out: Path) -> list[dict]:
    zpath, member = item
    base = member.rsplit("/", 1)[-1]
    m = NAME.match(base)
    with zipfile.ZipFile(zpath) as z:
        d = sio.loadmat(io.BytesIO(z.read(member)))
    arr = d[base[:-4]]
    x = arr[:, 1:3]
    n, f, v = int(m["n"]), int(m["f"]), int(m["v"])
    load_n = round(v / 0.499)
    load_nom = min((0, 1000, 1400, 1800), key=lambda L: abs(L - load_n))
    label = 0 if n == 0 else (1 if n <= 3 else 3)
    row = {"source_file": member, "dataset": "dirg", "lab": "polito", "rig": "dirg", "unit": "dirg/B1",
           "bearing_id": f"dirg/B1-{n}A", "bearing_model": "roller Z10 d9.0 D40.5", "condition": f"{f}Hz_{load_nom}N",
           "rpm": f * 60, "varying_speed": 0, "load": load_n, "load_unit": "N radial", "label": label,
           "fault_raw": f"{n}A", "severity": SEVERITY.get(n, 0), "damage_mode": "artificial", "repeat": int(m["m"]),
           "note": "rpm is nominal; actual is lower under load"}
    return [write_record(out, base[:-4], x, FS_RAW, row, ["A1_radial_y", "A1_radial_z"])]


def main() -> None:
    a = common_args(__doc__).parse_args()
    items = []
    for zp in sorted(a.raw_dir.rglob("VariableSpeedAndLoad.zip")):
        with zipfile.ZipFile(zp) as z:
            items += [(str(zp), n) for n in z.namelist() if NAME.match(n.rsplit("/", 1)[-1])]
    Bank(a.out, "dirg", {"lab": "Politecnico di Torino", "geometry": "Z=10, d=9.0 mm, D=40.5 mm, alpha=0 (Table 1)"}).run(
        items, job, jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
