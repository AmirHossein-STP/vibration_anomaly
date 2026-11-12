"""WP20 cache: geometry-free order bins (method v1.1's detection features) for
every Phase 4 bank set, on the same window grid as Phase 3 (v2_cache.rows_of:
1 s windows, 0.5 s hop; 20-rev order-tracked windows where speed is measured).
Also writes a sha256 per record so duplicates can be found (leakage check).

Records left out here, as notes/34 §2 fixes: other_fault != "" and varying
speed without measured revolutions.

Usage (box, after `box stage <names>`):
    python scripts/analysis/p4_cache.py --jobs 8 [--datasets jnu dlr ...]
Output: outputs/p4/cache/<dataset>_geofree_<fp>.csv.gz, outputs/p4/cache/hashes.csv
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from domain_adaptation.data import bank as B
from domain_adaptation.bearings import lookup
from domain_adaptation.data.public_datasets import Recording
from domain_adaptation.features.envelope import FEATURE_NAMES
from domain_adaptation.features.geofree import BIN_NAMES
from v2_cache import rows_of

BANK_SETS = ["jnu", "dlr", "pla", "dirg", "sqv", "upm_a", "upm_b", "upm_c", "uos_a", "uos_b", "uos_c",
             "mafaulda", "sdust", "saarland"]
OUT = Path("outputs/p4/cache")
EXTRA = ["bearing_id", "bearing_model", "load", "position", "severity", "repeat", "varying_speed", "rpm_nominal",
         "lab", "rig"]
# physics lines (method v1.0 / v1.1 typing) only where the geometry is catalogued with a source (notes/34 §2)
GEOMETRY = {"dirg": "DIRG B1 roller", "sdust": "SDUST 6205", "mafaulda": "MAFAULDA ABVT", "sqv": "NSK 6203ZZ"}
SOURCES = [Path(p) for p in ("src/domain_adaptation/features/geofree.py", "src/domain_adaptation/features/cot.py",
                             "src/domain_adaptation/data/bank.py", "scripts/analysis/v2_cache.py",
                             "scripts/analysis/p4_cache.py")]


def root(ds: str) -> Path:
    return Path("data") / ds


def fingerprint(ds: str, fset: str = "geofree") -> str:
    h = hashlib.sha256(b"".join(p.read_bytes() for p in SOURCES))
    if fset != "geofree":
        h.update(fset.encode() + Path("src/domain_adaptation/features/envelope.py").read_bytes()
                 + Path("src/domain_adaptation/bearings.py").read_bytes())
    h.update((root(ds) / "records.csv").read_bytes())
    return h.hexdigest()[:12]


def cache_path(ds: str, fset: str = "geofree") -> Path:
    return OUT / f"{ds}_{fset}_{fingerprint(ds, fset)}.csv.gz"


def load_p4(ds: str, fset: str = "geofree") -> pd.DataFrame:
    p = cache_path(ds, fset)
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing or stale: run scripts/analysis/p4_cache.py on the box")
    return pd.read_csv(p, keep_default_na=False, na_values=[""], low_memory=False)


def usable(df: pd.DataFrame) -> pd.Series:
    varying = df["varying_speed"].astype(int) == 1
    return (df["other_fault"].astype(str) == "") & (~varying | (df["has_revs"].astype(int) == 1))


def job(args) -> tuple[list[dict], dict]:
    ds, row, fset = args
    r = root(ds)
    x = B.load_signal(r, row, 0)
    q = np.load(r / "sig" / f"{row['rec_id']}.npy", allow_pickle=False)
    digest = {"dataset": ds, "rec_id": row["rec_id"], "sha256": hashlib.sha256(q.tobytes()).hexdigest(),
              "sha256_ch0_head": hashlib.sha256(q[: 12000 * 5, 0].tobytes()).hexdigest(), "n": len(q)}
    ph = B.phase_revs(r, row, len(x)) if int(row["varying_speed"]) else None
    rpm = B._num(row["rpm"])
    extra = {k: row.get(k, "") for k in EXTRA if k in row}
    extra["rpm_nominal"] = rpm if rpm is not None else ""
    rec = Recording(dataset=ds, unit=row["unit"], condition=str(row["condition"]), recording=row["rec_id"],
                    label=int(row["label"]), state="healthy" if int(row["label"]) == 0 else "faulty", fs=12000.0,
                    signal=x.astype(np.float64), rpm=rpm, phase_revs=ph,
                    meta={"channel": str(row["channels"]).split(";")[0], "extra": extra})
    g = lookup(GEOMETRY[ds]) if fset == "cpw" else None
    return rows_of(rec, g, row["damage_mode"], fset), digest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=BANK_SETS)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--set", default="geofree", choices=["geofree", "cpw"])
    a = ap.parse_args()
    names = BIN_NAMES if a.set == "geofree" else FEATURE_NAMES
    if a.set == "cpw":
        a.datasets = [d for d in a.datasets if d in GEOMETRY]
    OUT.mkdir(parents=True, exist_ok=True)
    hpath = OUT / "hashes.csv"
    hashes = pd.read_csv(hpath) if hpath.is_file() else pd.DataFrame()
    for ds in a.datasets:
        p = cache_path(ds, a.set)
        if p.is_file():
            print(f"[{ds}] current: {p}")
            continue
        t0 = time.time()
        recs = B.records(root(ds))
        keep = recs[usable(recs)]
        print(f"[{ds}] {len(keep)}/{len(recs)} records usable", flush=True)
        rows, digs = [], []
        with ProcessPoolExecutor(a.jobs) as ex:
            for part, dg in ex.map(job, [(ds, r, a.set) for r in keep.to_dict("records")], chunksize=2):
                rows += part
                digs.append(dg)
        df = pd.DataFrame(rows)
        df = df[[c for c in df.columns if c not in names] + names]
        tmp = p.with_suffix(".tmp.gz")
        df.to_csv(tmp, index=False, float_format="%.7g")
        tmp.rename(p)
        if a.set == "geofree":
            if len(hashes):
                hashes = hashes[hashes.dataset != ds]
            hashes = pd.concat([hashes, pd.DataFrame(digs)], ignore_index=True)
            hashes.to_csv(hpath, index=False)
        print(f"[{ds}] {len(df)} windows in {time.time() - t0:.0f} s -> {p}", flush=True)
    # leakage: identical signals anywhere in the bank
    dup = hashes[hashes.duplicated("sha256", keep=False)].sort_values("sha256")
    duph = hashes[hashes.duplicated("sha256_ch0_head", keep=False)].sort_values("sha256_ch0_head")
    print(f"duplicates: {len(dup)} records share a full-signal hash, {len(duph)} share the first 5 s of channel 0")
    pd.concat([dup.assign(kind="full"), duph.assign(kind="head5s")]).to_csv(OUT / "duplicates.csv", index=False)


if __name__ == "__main__":
    main()
