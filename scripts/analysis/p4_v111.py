"""notes/38: P1 v1.1.1 (geometry-free bins that are never empty, plus a
reference empty-bin mask) and P2 two-speed self-calibration, on the 18 sets.

    python scripts/analysis/p4_v111.py cache --jobs 8   # geofree2 caches (needs data staged)
    python scripts/analysis/p4_v111.py eval             # P1 + P2 + parity report

Output: outputs/p4/cache2/*.csv.gz (not committed), outputs/p4/v111/{report.md, p1.csv, p2.csv, summary.json}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
import p4_cache  # noqa: E402
import v2_cache  # noqa: E402
from domain_adaptation.data import bank as B  # noqa: E402
from domain_adaptation.features.geofree import BIN_NAMES  # noqa: E402
from domain_adaptation.features.geofree2 import geofree2_features, geofree2_features_cot  # noqa: E402
from domain_adaptation.method import conformal_threshold, default_groups, log_lines  # noqa: E402
from p4_baselines import BANK_SETS, ORIGINAL, folds_of, prepare, reference_condition, summarise  # noqa: E402

OUT2 = Path("outputs/p4/cache2")
OUT = Path("outputs/p4/v111")
SETS = BANK_SETS + ORIGINAL
EMPTY_SD = 1e-4
CAP = 3000
v2_cache.FEATURE_SETS["geofree2"] = (geofree2_features, geofree2_features_cot, BIN_NAMES, OUT2)


# ---------------------------------------------------------------- caches

def fingerprint(ds: str) -> str:
    h = hashlib.sha256(Path("src/domain_adaptation/features/geofree2.py").read_bytes()
                       + Path("src/domain_adaptation/features/cot.py").read_bytes())
    h.update((p4_cache.fingerprint(ds) if ds in BANK_SETS else v2_cache.fingerprint(ds, "geofree")).encode())
    return h.hexdigest()[:12]


def cache2(ds: str) -> Path:
    return OUT2 / f"{ds}_geofree2_{fingerprint(ds)}.csv.gz"


def loader2(ds: str) -> pd.DataFrame:
    p = cache2(ds)
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing: run `p4_v111.py cache` on the box")
    return pd.read_csv(p, keep_default_na=False, na_values=[""], low_memory=False)


def _bank_job(args):
    return p4_cache.job(args)[0]


def build_caches(jobs: int) -> None:
    OUT2.mkdir(parents=True, exist_ok=True)
    for ds in SETS:
        p = cache2(ds)
        if p.is_file():
            print(f"[{ds}] current: {p}"); continue
        t0 = time.time()
        rows = []
        with ProcessPoolExecutor(jobs) as ex:
            if ds in BANK_SETS:
                recs = B.records(p4_cache.root(ds))
                items = [(ds, r, "geofree2") for r in recs[p4_cache.usable(recs)].to_dict("records")]
                for part in ex.map(_bank_job, items, chunksize=2):
                    rows += part
            else:
                for part in ex.map(v2_cache._job, [(ds, k, "geofree2") for k in v2_cache.keys(ds)], chunksize=4):
                    rows += part
        df = pd.DataFrame(rows)
        df = df[[c for c in df.columns if c not in BIN_NAMES] + BIN_NAMES]
        tmp = p.with_suffix(".tmp.gz")
        df.to_csv(tmp, index=False, float_format="%.7g")
        tmp.rename(p)
        print(f"[{ds}] {len(df)} windows in {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- scoring

def cap(f: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return f if len(f) <= CAP else f.iloc[np.sort(rng.choice(len(f), CAP, replace=False))]


def speeds(f: pd.DataFrame, fallback: float) -> np.ndarray:
    v = pd.to_numeric(f.rpm, errors="coerce").to_numpy(dtype=np.float64)
    return np.where(np.isfinite(v) & (v > 0), v, fallback)


def make_scorer(ref: pd.DataFrame, mask: bool, a: np.ndarray | None = None, v_ref: float | None = None):
    """fit_baseline's rule (cross-fitted max z, conformal threshold) on optionally
    detrended log bins, max taken over bins not empty in the reference when mask."""
    def D(f):
        L = log_lines(f[BIN_NAMES].to_numpy(dtype=np.float64))
        if a is not None:
            L = L - a[None] * np.log(speeds(f, v_ref) / v_ref)[:, None]
        return L
    L = D(ref)
    mu, sd = L.mean(0), L.std(0) + 1e-12
    valid = sd > EMPTY_SD if mask else np.ones(len(BIN_NAMES), bool)
    if not valid.any():
        valid[:] = True
    groups = default_groups(ref.recording.astype(str).to_numpy(), ref.t0.to_numpy())
    cal = np.empty(len(L))
    for g in np.unique(groups):
        m = groups == g
        mu_g, sd_g = L[~m].mean(0), L[~m].std(0) + 1e-12
        cal[m] = ((L[m] - mu_g) / sd_g)[:, valid].max(1)
    score = lambda f: ((D(f) - mu) / sd)[:, valid].max(1)
    return score, conformal_threshold(cal)


def adjust_mask(b, ref):
    return make_scorer(ref, mask=True)


def metrics(score, thr, neg, pos) -> dict:
    sn = score(neg) if len(neg) else np.zeros(0)
    sp = score(pos) if len(pos) else np.zeros(0)
    auc = (float(roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(len(sp))], np.r_[sn, sp]))
           if len(sn) and len(sp) else np.nan)
    return {"auc_all": auc, "fa": float((sn > thr).mean()) if len(sn) else np.nan,
            "recall_all": float((sp > thr).mean()) if len(sp) else np.nan, "n_neg": len(sn), "n_pos": len(sp)}


# ---------------------------------------------------------------- P2

def cond_order(ds: str, h: pd.DataFrame) -> list[str]:
    c = h.groupby("condition").agg(speed=("speed", "first"), load=("load_n", "first"),
                                   pos=("position", "first")).reset_index()
    c["notA"] = (c.pos.astype(str) != "A") if ds == "saarland" else False
    c = c.sort_values(["speed", "load", "notA", "condition"], na_position="last")
    return list(c.condition)


def two_speed(ds: str, df: pd.DataFrame, mask: bool) -> list[dict]:
    out = []
    for u, d in df.groupby("unit"):
        h, f = d[d.label == 0], d[d.label > 0]
        if h.empty:
            continue
        R = reference_condition(ds, h)
        rest = [c for c in cond_order(ds, h) if c not in R]
        if len(rest) < 2:
            continue
        R2 = rest[0]
        ref1 = cap(h[h.condition.isin(R) & (h.half == 1)])
        refR2 = cap(h[(h.condition == R2) & (h.half == 1)])
        if len(ref1) < 9 or len(refR2) < 9:
            continue
        ref2 = pd.concat([ref1, refR2])
        v_ref = float(np.median(speeds(ref1, np.nan)))
        v2 = float(np.median(speeds(refR2, v_ref)))
        r = np.log(v2 / v_ref)
        flat = abs(r) < np.log(1.05)
        a = np.zeros(len(BIN_NAMES)) if flat else \
            (log_lines(refR2[BIN_NAMES].to_numpy(float)).mean(0) - log_lines(ref1[BIN_NAMES].to_numpy(float)).mean(0)) / r
        scorers = {"single": make_scorer(ref1, mask), "pool": make_scorer(ref2, mask),
                   "slope": make_scorer(ref2, mask, a, v_ref)}
        for c in sorted(set(d.condition) - set(R) - {R2}):
            neg = cap(h[(h.condition == c) & (h.half == 2)])
            pos = cap(f[f.condition == c])
            for name, (sc, thr) in scorers.items():
                out.append({"dataset": ds, "unit": u, "condition": c, "variant": name, "R2": R2,
                            "speed_ratio_R2": float(np.exp(r)), "flat": flat, **metrics(sc, thr, neg, pos)})
    return out


def agg_p2(rows: pd.DataFrame) -> pd.DataFrame:
    pu = rows.groupby(["variant", "dataset", "unit"]).agg(auc=("auc_all", "mean"), fa=("fa", "mean"),
                                                          fw=("fa", "max")).reset_index()
    return pu.groupby(["variant", "dataset"])[["auc", "fa", "fw"]].mean().reset_index()


# ---------------------------------------------------------------- evaluation

def parity(ds: str) -> float:
    """Fraction of windows whose v1.1.1 bins equal v1.1's exactly."""
    a = p4_cache.load_p4(ds) if ds in BANK_SETS else v2_cache.load_v2(ds, fset="geofree")
    b = loader2(ds)
    key = ["unit", "condition", "recording", "win"]      # PU repeats recording ids across conditions
    for f in (a, b):
        for c in ("unit", "condition", "recording"):
            f[c] = f[c].astype(str)
    m = a[key + BIN_NAMES].merge(b[key + BIN_NAMES], on=key, suffixes=("_a", "_b"))
    same = np.all(m[[f"{c}_a" for c in BIN_NAMES]].to_numpy() == m[[f"{c}_b" for c in BIN_NAMES]].to_numpy(), axis=1)
    return float(same.mean()) if len(m) else np.nan


def evaluate() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p1, p2, par = [], [], {}
    for ds in SETS:
        f1, f2 = prepare(ds), prepare(ds, loader2)
        par[ds] = parity(ds)
        for name, frame, adj in (("v1.1", f1, None), ("v1.1+mask", f1, adjust_mask), ("v1.1.1", f2, adjust_mask)):
            p1 += [{**r, "variant": name} for r in folds_of(ds, frame, np.random.default_rng(0), adj, adjust_sc=adj is not None)]
        for feat, frame in (("v1.1", f1), ("v1.1.1", f2)):
            p2 += [{**r, "features": feat} for r in two_speed(ds, frame, mask=feat == "v1.1.1")]
        print(f"[{ds}] parity {par[ds]:.4f}", flush=True)
    p1, p2 = pd.DataFrame(p1), pd.DataFrame(p2)
    p1.to_csv(OUT / "p1.csv", index=False, float_format="%.5g")
    p2.to_csv(OUT / "p2.csv", index=False, float_format="%.5g")
    s1 = {v: summarise(d) for v, d in p1.groupby("variant")}
    (OUT / "summary.json").write_text(json.dumps({"p1": s1, "parity": par}, indent=1, default=float))
    report(s1, p2, par)


def report(s1: dict, p2: pd.DataFrame, par: dict) -> None:
    f = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    V = ["v1.1", "v1.1+mask", "v1.1.1"]
    get = lambda v, ds, fold, k: s1[v].get(ds, {}).get(fold, {}).get(k, np.nan)
    L = ["# notes/38: v1.1.1 and two-speed self-calibration", "", "## P1: v1.1.1", "",
         "| set | parity | " + " | ".join(f"SC AUC {v}" for v in V) + " | " + " | ".join(f"CG AUC {v}" for v in V)
         + " | " + " | ".join(f"CG FA / worst {v}" for v in V) + " |",
         "|---|---|" + "---|" * 9]
    acc: dict[str, list] = {}
    for ds in SETS:
        L.append(f"| {ds} | {f(par.get(ds))} | " + " | ".join(f(get(v, ds, 'SC_all', 'auc_all')) for v in V) + " | "
                 + " | ".join(f(get(v, ds, 'CG', 'auc_all')) for v in V) + " | "
                 + " | ".join(f"{f(get(v, ds, 'CG', 'fa'))} / {f(get(v, ds, 'CG', 'fa_worst'))}" for v in V) + " |")
        for v in V:
            for fold, k in (("SC_all", "auc_all"), ("CG", "auc_all"), ("CG", "fa"), ("CG", "fa_worst")):
                acc.setdefault(f"{v}:{fold}:{k}", []).append(get(v, ds, fold, k))
    M = {k: float(np.nanmean(x)) for k, x in acc.items()}
    L.append("| **mean** | | " + " | ".join(f(M[f'{v}:SC_all:auc_all']) for v in V) + " | "
             + " | ".join(f(M[f'{v}:CG:auc_all']) for v in V) + " | "
             + " | ".join(f"{f(M[f'{v}:CG:fa'])} / {f(M[f'{v}:CG:fa_worst'])}" for v in V) + " |")
    drops = [ds for ds in SETS if get("v1.1.1", ds, "SC_all", "auc_all") < get("v1.1", ds, "SC_all", "auc_all") - 0.02]
    g1 = M["v1.1.1:SC_all:auc_all"] >= M["v1.1:SC_all:auc_all"] - 0.005 and not drops
    g2 = M["v1.1.1:CG:fa_worst"] < M["v1.1:CG:fa_worst"]
    g3 = M["v1.1.1:CG:auc_all"] >= M["v1.1:CG:auc_all"] - 0.02
    L += ["", f"Adoption (notes/38 P1): SC AUC {M['v1.1.1:SC_all:auc_all']:.3f} vs {M['v1.1:SC_all:auc_all']:.3f} "
          f"(sets down > 0.02: {drops or 'none'}) {'ok' if g1 else 'FAIL'}; CG worst FA {M['v1.1.1:CG:fa_worst']:.3f} < "
          f"{M['v1.1:CG:fa_worst']:.3f} {'ok' if g2 else 'FAIL'}; CG AUC {M['v1.1.1:CG:auc_all']:.3f} ≥ "
          f"{M['v1.1:CG:auc_all'] - 0.02:.3f} {'ok' if g3 else 'FAIL'} -> **{'ADOPT' if g1 and g2 and g3 else 'NOT ADOPTED'}**",
          "", "## P2: two-speed self-calibration (units with ≥ 3 conditions; tests at c ∉ {R, R2})", "",
          "| features | variant | sets | AUC | FA | worst-unit FA |", "|---|---|---|---|---|---|"]
    if len(p2):
        for feat, d in p2.groupby("features"):
            a = agg_p2(d)
            for v in ("single", "pool", "slope"):
                x = a[a.variant == v]
                L.append(f"| {feat} | {v} | {len(x)} | {x.auc.mean():.3f} | {x.fa.mean():.3f} | {x.fw.mean():.3f} |")
        L += ["", "Per set (v1.1.1 features): AUC single / pool / slope; worst FA single / pool / slope", ""]
        a = agg_p2(p2[p2.features == "v1.1.1"]).pivot(index="dataset", columns="variant")
        for ds in a.index:
            r = a.loc[ds]
            L.append(f"- {ds}: AUC {r[('auc', 'single')]:.3f} / {r[('auc', 'pool')]:.3f} / {r[('auc', 'slope')]:.3f}; "
                     f"worst FA {r[('fw', 'single')]:.3f} / {r[('fw', 'pool')]:.3f} / {r[('fw', 'slope')]:.3f}")
        flat = p2[p2.flat].dataset.unique().tolist()
        L += ["", f"Units whose R and R2 speeds differ by < 5% (slope set to 0): sets {flat or 'none'}."]
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "eval"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    build_caches(a.jobs) if a.cmd == "cache" else evaluate()


if __name__ == "__main__":
    main()
