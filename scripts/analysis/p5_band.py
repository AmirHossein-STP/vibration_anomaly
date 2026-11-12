"""WP31 (notes/40): does sample rate and demodulation band limit detection?

    python scripts/analysis/p5_band.py audit            # WP31a: within-set oracle vs max z (12 kHz caches)
    python scripts/analysis/p5_band.py cache --jobs 8   # WP31c features: rate x band, native-rate sources
    python scripts/analysis/p5_band.py eval             # WP31c folds, arms, adoption

Output: outputs/p5/wp31/{audit.md, audit.csv, report.md, rows.csv, summary.json};
        outputs/p5/cache_band/*.csv.gz (not committed)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
import p4_cache  # noqa: E402
from domain_adaptation.data import bank as B  # noqa: E402
from domain_adaptation.data import public_datasets as pdx  # noqa: E402
from domain_adaptation.features.cot import angle_resample, time_envelope  # noqa: E402
from domain_adaptation.features.geofree import BIN_NAMES, _spectrum  # noqa: E402
from domain_adaptation.features.geofree2 import read_bins_interp  # noqa: E402
from domain_adaptation.method import fit_geofree, log_lines  # noqa: E402
from p4_baselines import halves, prepare, reference_condition  # noqa: E402
from p4_v111 import SETS as SETS12, cap, cond_order, loader2  # noqa: E402

OUT = Path("outputs/p5/wp31")
CACHE = Path("outputs/p5/cache_band")
RATES = (12000, 25600, 51200)
BANDS = {12000: [None, (500, 2000), (2000, 4000), (4000, 5800)],
         25600: [None, (500, 2000), (2000, 4000), (4000, 6500), (6500, 10000)],
         51200: [None, (500, 2000), (2000, 4000), (4000, 6500), (6500, 10000), (10000, 16000), (16000, 24000)]}
HR_SETS = ["jnu", "dlr", "dirg", "sqv", "upm_a", "upm_b", "upm_c", "mafaulda", "sdust", "saarland"]
ORIG = ["hust", "ottawa_2018"]
SETS = HR_SETS + ORIG
COT_REVS, COT_HOP, COT_SPR = 20, 10, 128
SOURCES = [Path(p) for p in ("src/domain_adaptation/features/geofree2.py", "src/domain_adaptation/features/cot.py",
                             "scripts/analysis/p5_band.py")]


def cols(k: int) -> list[str]:
    return [f"b{k}_{b}" for b in BIN_NAMES]


# ---------------------------------------------------------------- records

def resample(x: np.ndarray, fs: float, rho: int) -> tuple[np.ndarray, float]:
    target = min(int(round(fs)), rho)
    if target == int(round(fs)):
        return x, float(fs)
    r = Fraction(target, int(round(fs))).limit_denominator(1000)
    return resample_poly(x, r.numerator, r.denominator), float(target)


def records(ds: str) -> list[dict]:
    """Lightweight record descriptors; signals are loaded inside the worker."""
    if ds in HR_SETS:
        root = Path("data") / f"{ds}_hr"
        recs = B.records(root)
        keep = recs[p4_cache.usable(recs)]
        return [{"ds": ds, "kind": "bank", "root": str(root), "row": r} for r in keep.to_dict("records")]
    if ds == "hust":
        return [{"ds": ds, "kind": "hust", "key": p.stem} for p in sorted(Path("data/hust").glob("*.mat"))]
    return [{"ds": ds, "kind": "ott18", "key": p.stem} for p in sorted(Path("data/ottawa_2018").glob("*.mat"))]


def load(item: dict) -> list[pdx.Recording]:
    if item["kind"] == "bank":
        root, row = Path(item["root"]), item["row"]
        x = B.load_signal(root, row, 0).astype(np.float64)
        ph = B.phase_revs(root, row, len(x)) if int(row["varying_speed"]) else None
        rpm = B._num(row["rpm"])
        meta = {"extra": {k: row.get(k, "") for k in p4_cache.EXTRA if k in row}}
        meta["extra"]["rpm_nominal"] = rpm if rpm is not None else ""
        return [pdx.Recording(item["ds"], row["unit"], str(row["condition"]), row["rec_id"], int(row["label"]),
                              "healthy" if int(row["label"]) == 0 else "faulty", B.rate(row), x, rpm=rpm,
                              phase_revs=ph, meta=meta)]
    if item["kind"] == "hust":
        return list(pdx.hust(Path("data/hust"), only=item["key"]))
    return list(pdx.ottawa2018(Path("data/ottawa_2018"), only=item["key"]))



def window_rows(rec: pdx.Recording, rho: int) -> list[dict]:
    x, fs = resample(np.asarray(rec.signal, dtype=np.float64), rec.fs, rho)
    bands = [b for b in BANDS[rho] if b is None or b[1] < fs / 2]
    base = {"dataset": rec.dataset, "unit": rec.unit, "condition": rec.condition, "recording": rec.recording,
            "label": rec.label, "state": rec.state, "fs_used": fs, "n_bands": len(bands),
            **rec.meta.get("extra", {})}
    out = []
    if rec.phase_revs is None:
        win, hop = int(fs), int(fs // 2)
        rpm = rec.rpm
        for i, s in enumerate(range(0, len(x) - win + 1, hop)):
            w = x[s:s + win]
            r = {**base, "win": i, "t0": round(s / fs, 4), "rpm": rpm}
            for k, b in enumerate(bands):
                env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                f, spec = _spectrum(env, 1.0 / fs)
                r.update(zip(cols(k), read_bins_interp(f / (rpm / 60.0), spec).values()))
            out.append(r)
        return out
    phase = np.interp(np.arange(len(x)) / fs, np.arange(len(rec.phase_revs)) / rec.fs, rec.phase_revs)
    starts = np.searchsorted(phase, phase[0] + np.arange(0, phase[-1] - phase[0], COT_HOP))
    for i, a in enumerate(starts):
        b_ = np.searchsorted(phase, phase[a] + COT_REVS)
        if b_ >= len(x):
            break
        w, ph = x[a:b_], phase[a:b_]
        r = {**base, "win": i, "t0": round(a / fs, 4), "rpm": 60.0 * COT_REVS / ((b_ - a) / fs)}
        for k, b in enumerate(bands):
            env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
            env_a, _ = angle_resample(env, ph, COT_SPR)
            o, spec = _spectrum(env_a, 1.0 / COT_SPR)
            r.update(zip(cols(k), read_bins_interp(o, spec).values()))
        out.append(r)
    return out


def _job(args) -> list[dict]:
    item, rho = args
    rows = []
    for rec in load(item):
        if rec.dataset == "hust":
            rec.meta.setdefault("extra", {})
        rows += window_rows(rec, rho)
    return rows


def fingerprint(ds: str, rho: int) -> str:
    h = hashlib.sha256(b"".join(p.read_bytes() for p in SOURCES) + f"{ds}:{rho}".encode())
    if ds in HR_SETS:
        h.update((Path("data") / f"{ds}_hr" / "records.csv").read_bytes())
    return h.hexdigest()[:12]


def cache_path(ds: str, rho: int) -> Path:
    return CACHE / f"{ds}_r{rho}_{fingerprint(ds, rho)}.csv.gz"


def build(jobs: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for ds in SETS:
        items = records(ds)
        for rho in RATES:
            p = cache_path(ds, rho)
            if p.is_file():
                print(f"[{ds} {rho}] current"); continue
            t0 = time.time()
            rows = []
            with ProcessPoolExecutor(jobs) as ex:
                for part in ex.map(_job, [(it, rho) for it in items], chunksize=2):
                    rows += part
            df = pd.DataFrame(rows)
            tmp = p.with_suffix(".tmp.gz")
            df.to_csv(tmp, index=False, float_format="%.7g")
            tmp.rename(p)
            print(f"[{ds} {rho}] {len(df)} windows, bands {sorted(df.n_bands.unique())}, "
                  f"fs used {sorted(df.fs_used.unique())} in {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- folds

def frame(ds: str, rho: int) -> pd.DataFrame:
    df = pd.read_csv(cache_path(ds, rho), keep_default_na=False, na_values=[""], low_memory=False)
    df["recording"] = df.recording.astype(str)
    df["condition"] = df.condition.astype(str)
    if ds == "hust":
        df["unit"] = df["unit"].map(lambda u: f"hust/{u}")
    elif ds == "ottawa_2018":
        df["unit"] = "ottawa_2018/rig"
    df["load_n"] = pd.to_numeric(df.get("load", np.nan), errors="coerce")
    df["speed"] = pd.to_numeric(df.get("rpm_nominal", df.rpm), errors="coerce")
    if "position" not in df:
        df["position"] = ""
    return halves(ds, df)


def arm_cols(df: pd.DataFrame, arm: str) -> list[str]:
    if arm == "full":
        return cols(0)
    k = int(df.n_bands.min())
    return [c for j in range(k) for c in cols(j)]


def score(ref: pd.DataFrame, neg: pd.DataFrame, pos: pd.DataFrame, cs: list[str]) -> dict | None:
    if len(ref) < 9:
        return None
    from domain_adaptation.method import default_groups
    groups = default_groups(ref.recording.to_numpy(), ref.t0.to_numpy())
    if len(np.unique(groups)) < 2:
        return None
    sc, thr = fit_geofree(ref[cs].to_numpy(float), groups)
    sn = sc(neg[cs].to_numpy(float)) if len(neg) else np.zeros(0)
    sp = sc(pos[cs].to_numpy(float)) if len(pos) else np.zeros(0)
    auc = float(roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(len(sp))], np.r_[sn, sp])) if len(sn) and len(sp) else np.nan
    return {"auc_all": auc, "fa": float((sn > thr).mean()) if len(sn) else np.nan,
            "recall": float((sp > thr).mean()) if len(sp) else np.nan}


def folds(ds: str, df: pd.DataFrame, cs: list[str]) -> list[dict]:
    out = []
    for u, d in df.groupby("unit"):
        h, f = d[d.label == 0], d[d.label > 0]
        if h.empty:
            continue
        R = reference_condition(ds, h)
        rest = [c for c in cond_order(ds, h) if c not in R]
        R2 = rest[0] if rest else None
        refR = cap(h[h.condition.isin(R) & (h.half == 1)])
        refP2 = cap(h[h.condition.isin(set(R) | {R2}) & (h.half == 1)]) if R2 else None
        for c in sorted(set(d.condition)):
            neg, pos = cap(h[(h.condition == c) & (h.half == 2)]), cap(f[f.condition == c])
            b = {"dataset": ds, "unit": u, "condition": c}
            r = score(cap(h[(h.condition == c) & (h.half == 1)]), neg, pos, cs)
            if r:
                out.append({**b, "fold": "SC", **r})
            if c not in R:
                r = score(refR, neg, pos, cs)
                if r:
                    out.append({**b, "fold": "CG", **r})
            if refP2 is not None and c not in set(R) | {R2}:
                r = score(refP2, neg, pos, cs)
                if r:
                    out.append({**b, "fold": "P2", **r})
    return out


def agg(rows: pd.DataFrame) -> pd.DataFrame:
    pu = rows.groupby(["arm", "rho", "fold", "dataset", "unit"]).agg(auc=("auc_all", "mean"), fa=("fa", "mean"),
                                                                     fw=("fa", "max"))
    return pu.groupby(["arm", "rho", "fold", "dataset"]).mean().reset_index()


def evaluate() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in SETS:
        for rho in RATES:
            df = frame(ds, rho)
            for arm in ("full", "multi"):
                rows += [{**r, "arm": arm, "rho": rho} for r in folds(ds, df, arm_cols(df, arm))]
        print(f"[{ds}] done", flush=True)
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / "rows.csv", index=False, float_format="%.5g")
    a = agg(rows)
    # parity vs notes/38 (12 kHz full arm, SC) on overlapping sets
    v111 = json.loads(Path("outputs/p4/v111/summary.json").read_text())["p1"]["v1.1.1"]
    par = {}
    for ds in SETS:
        ref = v111.get(ds, {}).get("SC_all", {}).get("auc_all")
        mine = a[(a.arm == "full") & (a.rho == 12000) & (a.fold == "SC") & (a.dataset == ds)].auc
        if ref is not None and len(mine):
            par[ds] = float(mine.iloc[0] - ref)
    bad = {k: v for k, v in par.items() if abs(v) > 0.005}
    L = ["# WP31c: rate x band (notes/40)", "",
         f"Parity, 12 kHz full arm SC AUC minus notes/38 v1.1.1 (must be within 0.005): "
         + ", ".join(f"{k} {v:+.4f}" for k, v in par.items()), ""]
    if bad:
        (OUT / "report.md").write_text("\n".join(L + [f"**PARITY FAILED** {bad}"]) + "\n")
        raise SystemExit(f"parity failed: {bad}")
    get = lambda arm, rho, fold, k: a[(a.arm == arm) & (a.rho == rho) & (a.fold == fold)].set_index("dataset")[k]
    L += ["| set | " + " | ".join(f"SC AUC {arm} {rho // 1000}k" for rho in RATES for arm in ("full", "multi"))
          + " | " + " | ".join(f"P2 worst FA {arm} {rho // 1000}k" for rho in RATES for arm in ("full", "multi")) + " |",
          "|---|" + "---|" * 12]
    for ds in SETS:
        vals = []
        for k, fold in (("auc", "SC"), ("fw", "P2")):
            for rho in RATES:
                for arm in ("full", "multi"):
                    s = get(arm, rho, fold, k)
                    vals.append(f"{s[ds]:.3f}" if ds in s.index else "—")
        L.append(f"| {ds} | " + " | ".join(vals) + " |")
    base_sc, base_fw = get("full", 12000, "SC", "auc"), get("full", 12000, "P2", "fw")
    summ = {"parity": par, "arms": {}}
    L += ["", "| arm | SC AUC | CG AUC | CG FA | P2 AUC | P2 worst FA |", "|---|---|---|---|---|---|"]
    for rho in RATES:
        for arm in ("full", "multi"):
            m = {f"{fold}:{k}": float(get(arm, rho, fold, k).mean()) for fold in ("SC", "CG", "P2") for k in ("auc", "fa", "fw")}
            summ["arms"][f"{arm}:{rho}"] = m
            L.append(f"| {arm} {rho} | {m['SC:auc']:.3f} | {m['CG:auc']:.3f} | {m['CG:fa']:.3f} | {m['P2:auc']:.3f} | {m['P2:fw']:.3f} |")
    adopt = None
    L += ["", "## Adoption (notes/40)", ""]
    for rho in RATES:
        sc, fw = get("multi", rho, "SC", "auc"), get("multi", rho, "P2", "fw")
        common = sc.index.intersection(base_sc.index)
        g1 = sc[common].mean() >= base_sc[common].mean() + 0.03
        drops = [d for d in common if sc[d] < base_sc[d] - 0.02]
        cfw = fw.index.intersection(base_fw.index)
        g3 = fw[cfw].mean() <= base_fw[cfw].mean() + 0.02
        ok = g1 and not drops and g3
        L.append(f"- multi {rho}: SC AUC {sc[common].mean():.3f} vs {base_sc[common].mean():.3f} (+0.03 needed) "
                 f"{'ok' if g1 else 'no'}; sets down > 0.02: {drops or 'none'}; P2 worst FA {fw[cfw].mean():.3f} vs "
                 f"{base_fw[cfw].mean():.3f} {'ok' if g3 else 'no'} -> **{'PASS' if ok else 'fail'}**")
        if ok and adopt is None:
            adopt = rho
    summ["adopted_rate"] = adopt
    L.append(f"\n**Adopted rate: {adopt}** (None = no rate passes).")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- WP31a audit

def audit() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in SETS12:
        df = prepare(ds, loader2)
        for u, d in df.groupby("unit"):
            h, f = d[d.label == 0], d[d.label > 0]
            Z, Y, C, M = [], [], [], []
            for c in sorted(set(d.condition)):
                ref = cap(h[(h.condition == c) & (h.half == 1)])
                neg, pos = cap(h[(h.condition == c) & (h.half == 2)]), cap(f[f.condition == c])
                if len(ref) < 9 or neg.empty or pos.empty:
                    continue
                L = log_lines(ref[BIN_NAMES].to_numpy(float))
                mu, sd = L.mean(0), L.std(0) + 1e-12
                valid = sd > 1e-4
                for part, y in ((neg, 0), (pos, 1)):
                    z = (log_lines(part[BIN_NAMES].to_numpy(float)) - mu) / sd
                    z[:, ~valid] = 0.0
                    Z.append(np.clip(z, -50, 50)); Y.append(np.full(len(z), y)); C.append(np.full(len(z), c, dtype=object))
                    M.append(z[:, valid].max(1) if valid.any() else z.max(1))
            if len(Z) < 2:
                continue
            Z, Y, C, M = np.vstack(Z), np.concatenate(Y), np.concatenate(C), np.concatenate(M)
            conds = np.unique(C)
            if len(conds) < 2:
                continue
            for c in conds:
                tr, te = C != c, C == c
                if len(np.unique(Y[tr])) < 2 or len(np.unique(Y[te])) < 2:
                    continue
                lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Z[tr], Y[tr])
                rows.append({"dataset": ds, "unit": u, "condition": c,
                             "auc_oracle": roc_auc_score(Y[te], lr.decision_function(Z[te])),
                             "auc_maxz": roc_auc_score(Y[te], M[te])})
        print(f"[audit {ds}] {sum(r['dataset'] == ds for r in rows)} folds", flush=True)
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / "audit.csv", index=False, float_format="%.5g")
    s = rows.groupby(["dataset", "unit"])[["auc_oracle", "auc_maxz"]].mean().groupby("dataset").mean()
    L = ["# WP31a: head-room audit, 12 kHz v1.1.1 features (notes/40; diagnostic only)", "",
         "Leave-one-condition-out logistic regression on the 135 z (oracle, uses the set's own labels) vs max z,",
         "same windows. Units with >= 2 conditions holding both healthy and faulty windows.", "",
         "| set | oracle AUC | max-z AUC | gap |", "|---|---|---|---|"]
    for ds, r in s.iterrows():
        L.append(f"| {ds} | {r.auc_oracle:.3f} | {r.auc_maxz:.3f} | {r.auc_oracle - r.auc_maxz:+.3f} |")
    L.append(f"| **mean** | {s.auc_oracle.mean():.3f} | {s.auc_maxz.mean():.3f} | {(s.auc_oracle - s.auc_maxz).mean():+.3f} |")
    (OUT / "audit.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "cache", "eval"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    {"audit": audit, "cache": lambda: build(a.jobs), "eval": evaluate}[a.cmd]()


if __name__ == "__main__":
    main()
