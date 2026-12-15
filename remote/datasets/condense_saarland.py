"""Saarland University / ZeMA cylindrical roller bearing set (NU206-E-XL-TVP2,
artificial inner-ring damage, varying cross-influences) -> Phase 4 bank.

Source: Zenodo 15376389: Data.zip (CSV, columns Mod1/ai0..ai2 of one triaxial
accelerometer, 20 kHz, 60 s) and info.csv, which maps 1:1 onto the documented
measurements (readdata.py). info.csv is the index: a CSV member not in it is
not taken, and a row whose folder (damage / run / position) disagrees with its
file name is dropped and counted (some members in Data.zip are misfiled).
Bearings B10/B20/B30 are each measured undamaged (DamageState 0) and then with
inner-ring damage (1), so the unit is the bearing. Conditions: speed target
85/392/706/969 rpm x force level 0-3 x mounting position 1-4 (A-D).
Kept: ai0 and ai2 (the larger-amplitude axes; the axes are not named in the
metadata), first 30 s, to fit the vault.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from bank import Bank, common_args, jobs_arg, write_record

FS_RAW = 20000
KEEP_S = 30
DEFAULT_COLS = ["Mod1/ai0", "Mod1/ai2"]
ALL_COLS = ["Mod1/ai0", "Mod1/ai1", "Mod1/ai2"]


class Job:
    """Condense one Saarland CSV member with configurable channels and duration."""

    def __init__(self, all_channels: bool = False, keep_s: int = KEEP_S) -> None:
        self.cols = ALL_COLS if all_channels else DEFAULT_COLS
        self.channels = [c.split("/", 1)[-1] for c in self.cols]
        self.nrows = FS_RAW * keep_s if keep_s > 0 else None

    def __call__(self, item: tuple[str, dict], out: Path) -> list[dict]:
        zpath, r = item
        with zipfile.ZipFile(zpath) as z:
            df = pd.read_csv(io.BytesIO(z.read(r["member"])), usecols=self.cols, nrows=self.nrows)
        x = df[self.cols].to_numpy(dtype=np.float64)
        b, ds = int(r["Bearing"]), int(r["DamageState"])
        pos = "ABCD"[int(r["Position"]) - 1]
        row = {"source_file": r["member"], "dataset": "saarland", "lab": "zema", "rig": "saarland",
               "unit": f"saarland/B{b}", "bearing_id": f"saarland/B{b}", "bearing_model": "NU206-E-XL-TVP2",
               "condition": f"S{int(r['SpeedTarget'])}_F{int(r['ForceLevel'])}_P{pos}", "rpm": float(r["SpeedRPM"]),
               "varying_speed": 0, "load": int(r["ForceLevel"]), "load_unit": "force level 0-3",
               "label": 1 if ds else 0, "fault_raw": r["folder_damage"], "severity": float(r["DamageWidthMM"]),
               "damage_mode": "artificial", "position": pos, "repeat": int(r["Run"]),
               "note": ";".join(f"{k}={r[k]}" for k in ("SensorMounting", "CouplingMounting", "SecondShaft")
                                if str(r[k]) not in ("0", "0.0", "nan"))}
        rec = r["Filename"][:-4]
        return [write_record(out, rec, x, FS_RAW, row, self.channels)]


def main() -> None:
    p = common_args(__doc__)
    p.add_argument("--all-channels", action="store_true", help="Keep all 3 axes (ai0, ai1, ai2) instead of ai0/ai2 only")
    p.add_argument("--keep-s", type=int, default=KEEP_S, help="Seconds per recording to keep (0 = full recording)")
    a = p.parse_args()
    zp = next(a.raw_dir.rglob("Data.zip"))
    info = pd.read_csv(next(a.raw_dir.rglob("info.csv")))
    with zipfile.ZipFile(zp) as z:
        members = {n for n in z.namelist() if n.endswith(".csv")}
    items, missing, mism = [], 0, 0
    for _, r in info.iterrows():
        folder = r["FolderPath"].replace("\\", "/")
        member = f"{folder}/{r['Filename']}"
        if member not in members:
            missing += 1
            continue
        parts = folder.split("/")          # Data/Inner_Ring/B10/DNoD/R1/PA
        toks = r["Filename"][:-4].split("_")  # Inner Ring B10 DNoD R1 PA F0 S706 W1
        if parts[2:6] != toks[2:6]:
            mism += 1
            continue
        d = dict(r)
        d.update(member=member, folder_damage=parts[3])
        items.append((str(zp), d))
    print(f"saarland: info rows {len(info)}, csv members {len(members)}, taken {len(items)}, "
          f"not in zip {missing}, folder/name mismatch {mism}", flush=True)
    Bank(a.out, "saarland", {"lab": "Saarland University / ZeMA", "geometry": "NU206-E-XL-TVP2 [catalogue]",
                             "taken": len(items), "info_rows": len(info), "missing": missing,
                             "folder_name_mismatch": mism, "kept_seconds": a.keep_s if a.keep_s > 0 else "full"}).run(
        items, Job(all_channels=a.all_channels, keep_s=a.keep_s), jobs_arg(a.jobs))


if __name__ == "__main__":
    main()
