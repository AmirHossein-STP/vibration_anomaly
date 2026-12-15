"""Condense NLN-EMP Motor Current and Vibration Monitoring Dataset (4TU 2b61183e).

20.8 GB .7z (CC0) from Royal Netherlands Navy / NLDA / Univ. of Twente:
5 Wilcoxon 786B-10 accelerometers at 20 kHz, 12 s x 15 repeats per condition
across Motor-2 (50/75/100% -> 740/1110/1480 rpm) and Motor-4 (70% -> 2070 rpm).
Extracts Vibration/ from Dataset.7z into work_dir, condenses all 5 channels at
native 20 kHz (p4bank-2), and cleans up extracted CSVs.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from bank import Bank, common_args, jobs_arg, write_record

FS_RAW = 20000
CHANNELS = ["motor_nde_h", "motor_de_v", "motor_de_a", "pump_de_h", "pump_nde_v"]
RPM_MAP = {("Motor-2", "50"): 740, ("Motor-2", "75"): 1110, ("Motor-2", "100"): 1480, ("Motor-4", "70"): 2070}


def _label_for(fault: str) -> int:
    f = fault.lower()
    if f.startswith("healthy") or f == "new motor":
        return 0
    if f.startswith("bearing bpfi"):
        return 1
    if f.startswith("bearing bpfo"):
        return 2
    if f.startswith("bearing bsf"):
        return 3
    return 4


def _severity_for(fault: str) -> str:
    m = re.search(r"\s(\d+[A-Za-z]?)$", fault)
    return m.group(1) if m else "0"


def job(folder: Path, out: Path) -> list[dict]:
    # folder = .../Vibration/<setup>/<speed>/<fault>
    fault = folder.name
    speed = folder.parent.name
    setup = folder.parent.parent.name
    ch_files = [next(folder.glob(f"*-ch{i}.csv")) for i in range(1, 6)]
    dfs = [pd.read_csv(p, dtype=np.float64) for p in ch_files]
    repeat_cols = [c for c in dfs[0].columns if c != "time"]
    rpm = RPM_MAP.get((setup, speed), 0)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", fault).strip("_")
    label = _label_for(fault)
    sev = _severity_for(fault)
    records = []
    for rep in repeat_cols:
        x = np.column_stack([df[rep].to_numpy(dtype=np.float64) for df in dfs])
        rec = f"{setup}_{speed}_{slug}_r{int(rep):02d}"
        row = {
            "source_file": f"Vibration/{setup}/{speed}/{fault}",
            "dataset": "nln_emp",
            "lab": "nlda_twente",
            "rig": f"nln_emp/{setup}",
            "unit": f"nln_emp/{setup}",
            "bearing_id": f"nln_emp/{setup}",
            "bearing_model": "centrifugal_pump_rig",
            "condition": f"{setup}_{speed}pct_{rpm}rpm",
            "rpm": rpm,
            "varying_speed": 0,
            "load": int(speed),
            "load_unit": "speed_pct",
            "label": label,
            "fault_raw": fault,
            "severity": sev,
            "damage_mode": "artificial",
            "repeat": int(rep),
        }
        records.append(write_record(out, rec, x, FS_RAW, row, CHANNELS))
    return records


def _ensure_vibration_dir(raw_dir: Path, work_dir: Path) -> tuple[Path, Path | None]:
    direct = list(raw_dir.rglob("Vibration"))
    if direct and any(direct[0].rglob("*-ch1.csv")):
        return direct[0], None
    ex_dir = work_dir / "nln_emp_vib"
    ex_dir.mkdir(parents=True, exist_ok=True)
    inner = next(raw_dir.rglob("Dataset.7z"), None)
    if inner is None:
        outer = next(raw_dir.rglob("*.7z"))
        subprocess.run(["7z", "e", "-y", f"-o{ex_dir}", str(outer), "Dataset/Dataset.7z"], check=True)
        inner = ex_dir / "Dataset.7z"
    subprocess.run(["7z", "x", "-y", f"-o{ex_dir}", str(inner), "Vibration"], check=True)
    if inner.parent == ex_dir:
        inner.unlink()
    return ex_dir / "Vibration", ex_dir


def main() -> None:
    a = common_args(__doc__).parse_args()
    vib_dir, cleanup_dir = _ensure_vibration_dir(a.raw_dir, a.work)
    try:
        folders = sorted({p.parent for p in vib_dir.rglob("*-ch1.csv")})
        print(f"nln_emp: {len(folders)} condition folders found", flush=True)
        Bank(a.out, "nln_emp", {
            "lab": "Royal Netherlands Navy / NLDA / Univ. of Twente",
            "fs_raw": FS_RAW,
            "channels": CHANNELS,
        }).run(folders, job, jobs_arg(a.jobs))
    finally:
        if cleanup_dir and cleanup_dir.exists():
            shutil.rmtree(cleanup_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
