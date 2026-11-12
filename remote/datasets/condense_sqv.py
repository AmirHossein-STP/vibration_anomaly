"""SQV variable-speed set (SpectraQuest, NSK 6203) -> Phase 4 bank.

Source: GitHub shenliuuu/SQ-dataset-with-variable-speed-for-fault-diagnosis.
Folders NC, IF_1..3, OF_1..3 (inner / outer ring, mild / moderate / severe;
README Table 1). Each record REC<id> has two Crystal Instruments text exports:
_ch2 = vibration (g), _ch3 = the once-per-revolution speed pulse
(SpeedExtraction/SpeedExtraction.py reads ch3 as the pulse). 25.6 kHz, each run
accelerates from standstill, holds and decelerates (README §3). The
revolution times come from the pulse (spurious extra pulses removed); records
shorter than 5 s are dropped. One bearing per state: unit = rig.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from bank import Bank, common_args, jobs_arg, rev_times_from_pulses, write_record

FOLDER = re.compile(r"^(?P<s>NC|IF|OF)(?:_(?P<sev>\d))?$")
LABEL = {"NC": 0, "IF": 1, "OF": 2}
MIN_S = 5.0   # IF_1/REC3603 is a 1.5 s fragment whose pulse channel holds no pulse train


def read_export(p: Path) -> tuple[np.ndarray, float]:
    fs, skip = None, 0
    with open(p, "r", errors="replace") as f:
        for i, line in enumerate(f):
            if line.startswith("Sample Rate:"):
                fs = float(line.split("\t")[1])
            if line.startswith("X:"):
                skip = i + 1
                break
    y = pd.read_csv(p, sep="\t", skiprows=skip, header=None, usecols=[1], dtype=np.float64).to_numpy().ravel()
    return y, fs


def job(item: tuple[Path, Path], out: Path) -> list[dict]:
    vib, pulse = item
    m = FOLDER.match(vib.parent.name)
    x, fs = read_export(vib)
    p, fs2 = read_export(pulse)
    if fs != fs2 or len(p) != len(x):
        raise SystemExit(f"{vib}: channel mismatch ({fs}/{fs2}, {len(x)}/{len(p)})")
    if len(x) < MIN_S * fs:
        print(f"  drop {vib.parent.name}/{vib.name}: {len(x) / fs:.2f} s fragment", flush=True)
        return []
    revs = rev_times_from_pulses(p, fs)
    s = m["s"]
    rec = f"{vib.parent.name}_{vib.name.split('_')[0]}"
    row = {"source_file": f"{vib.parent.name}/{vib.name}", "dataset": "sqv", "lab": "sqv", "rig": "sqv",
           "unit": "sqv/rig", "bearing_id": f"sqv/{vib.parent.name}", "bearing_model": "NSK 6203",
           "condition": "runup-hold-rundown", "varying_speed": 1, "label": LABEL[s], "fault_raw": s,
           "severity": int(m["sev"] or 0), "damage_mode": "artificial"}
    return [write_record(out, rec, x, fs, row, ["vib"], revs)]


def main() -> None:
    a = common_args(__doc__).parse_args()
    items = []
    for v in sorted(a.raw_dir.rglob("*_ch2.txt")):
        p = v.with_name(v.name.replace("_ch2.txt", "_ch3.txt"))
        if FOLDER.match(v.parent.name) and p.is_file():
            items.append((v, p))
    Bank(a.out, "sqv", {"lab": "SQV (Liu et al., MSSP 2023)", "geometry": "NSK 6203 [catalogue]"}).run(
        items, job, jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
