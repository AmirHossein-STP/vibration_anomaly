"""WP25-A (notes/36): learn from source bearings how healthy geometry-free
spectra move with shaft speed, and carry a target's reference (recorded at
condition R only) to its other conditions.

    B1  per-bin slopes:   mu(v) = mu_R + a * log(v/v_R),  sd(v) = sd_R * exp(c * log(v/v_R))
    B3  threshold only:   thr(v) = thr_R * exp(k1 x + k2 |x|)   (applied as score / exp(.))

Leave-one-group-out (notes/33 §2 groups): a held-out group's transfer is fitted
on the other groups only. Folds, caps and rng are p4_baselines' CG folds, so
a = c = 0 reproduces v1.1 exactly (the floor row).

Usage (box): python scripts/analysis/p4_transfer.py
Output: outputs/p4/wp25/{folds.csv, summary.json, slopes.json, report.md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from domain_adaptation.features.geofree import BIN_NAMES
from domain_adaptation.method import conformal_threshold, default_groups, fit_baseline, log_lines
from p4_baselines import BANK_SETS, ORIGINAL, folds_of, prepare, summarise

OUT = Path("outputs/p4/wp25")
MIN_N = 9
CAP = 3000
GROUP = {"cwru": "G01", "pu": "G02", "ottawa_2018": "G03", "mafaulda": "G03", "sqv": "G03", "hust": "G06",
         "uos_a": "uos", "uos_b": "uos", "uos_c": "uos", "upm_a": "upm", "upm_b": "upm", "upm_c": "upm"}
SETS = BANK_SETS + ORIGINAL


def group_of(ds: str) -> str:
    return GROUP.get(ds, ds)


# ---------------------------------------------------------------- source statistics

def condition_stats(df: pd.DataFrame) -> list[dict]:
    """Healthy windows per (unit, condition): mean / log-sd of log bins, median speed."""
    out = []
    h = df[df.label == 0]
    for (u, c), d in h.groupby(["unit", "condition"]):
        rpm = pd.to_numeric(d.rpm, errors="coerce").to_numpy()
        if len(d) < MIN_N or not np.isfinite(rpm).any() or np.nanmedian(rpm) <= 0:
            continue
        L = log_lines(d[BIN_NAMES].to_numpy(dtype=np.float64))
        out.append({"unit": u, "condition": c, "n": len(d), "v": float(np.nanmedian(rpm)),
                    "m": L.mean(0), "s": np.log(L.std(0) + 1e-12), "frame": d})
    return out


def b1_pairs(stats: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """All ordered pairs within each unit -> x, dm, ds, w (each unit's weights sum to 1)."""
    xs, dms, dss, ws = [], [], [], []
    by_unit: dict[str, list[dict]] = {}
    for s in stats:
        by_unit.setdefault(s["unit"], []).append(s)
    for u, cs in by_unit.items():
        pairs = [(i, j) for i in cs for j in cs if i is not j and abs(np.log(j["v"] / i["v"])) > 1e-6]
        for i, j in pairs:
            xs.append(np.log(j["v"] / i["v"]))
            dms.append(j["m"] - i["m"])
            dss.append(j["s"] - i["s"])
            ws.append(1.0 / len(pairs))
    if not xs:
        return np.zeros(0), np.zeros((0, len(BIN_NAMES))), np.zeros((0, len(BIN_NAMES))), np.zeros(0)
    return np.array(xs), np.array(dms), np.array(dss), np.array(ws)


def fit_slopes(x: np.ndarray, d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least squares through the origin, per column of d."""
    den = float(np.sum(w * x * x))
    return (w * x) @ d / den if den > 0 else np.zeros(d.shape[1])


def b3_pairs(stats: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, y = log(q_j / thr_i), w) for every ordered pair within a unit."""
    rng = np.random.default_rng(0)
    xs, ys, ws = [], [], []
    by_unit: dict[str, list[dict]] = {}
    for s in stats:
        by_unit.setdefault(s["unit"], []).append(s)
    for u, cs in by_unit.items():
        rows = []
        for i in cs:
            fi = i["frame"]
            if len(fi) > CAP:
                fi = fi.iloc[np.sort(rng.choice(len(fi), CAP, replace=False))]
            groups = default_groups(fi.recording.astype(str).to_numpy(), fi.t0.to_numpy())
            if len(np.unique(groups)) < 2:
                continue
            b = fit_baseline(fi[BIN_NAMES].to_numpy(dtype=np.float64), groups)
            thr = conformal_threshold(b.cal_scores)
            if not np.isfinite(thr) or thr <= 0:
                continue
            for j in cs:
                if j is i or abs(np.log(j["v"] / i["v"])) < 1e-6:
                    continue
                q = float(np.quantile(b.score(j["frame"][BIN_NAMES].to_numpy(dtype=np.float64)), 0.90))
                if q > 0:
                    rows.append((np.log(j["v"] / i["v"]), np.log(q / thr)))
        for x, y in rows:
            xs.append(x); ys.append(y); ws.append(1.0 / len(rows))
    return np.array(xs), np.array(ys), np.array(ws)


def fit_b3(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    A = np.c_[x, np.abs(x)]
    sw = np.sqrt(w)[:, None]
    k, *_ = np.linalg.lstsq(A * sw, y * sw[:, 0], rcond=None)
    return k


# ---------------------------------------------------------------- target-side adjustments

def speed_x(frame: pd.DataFrame, v_ref: float) -> np.ndarray:
    v = pd.to_numeric(frame.rpm, errors="coerce").to_numpy(dtype=np.float64)
    v = np.where(np.isfinite(v) & (v > 0), v, v_ref)
    return np.log(v / v_ref)


def adjust_b1(a: np.ndarray, c: np.ndarray):
    def adjust(b, ref):
        v_ref = float(np.nanmedian(pd.to_numeric(ref.rpm, errors="coerce")))

        def score(f):
            x = speed_x(f, v_ref)[:, None]
            L = log_lines(f[BIN_NAMES].to_numpy(dtype=np.float64))
            return ((L - (b.mu + a * x)) / (b.sd * np.exp(c * x))).max(1)
        return score, conformal_threshold(b.cal_scores)
    return adjust


def adjust_b3(k: np.ndarray):
    def adjust(b, ref):
        v_ref = float(np.nanmedian(pd.to_numeric(ref.rpm, errors="coerce")))

        def score(f):
            x = speed_x(f, v_ref)
            return b.score(f[BIN_NAMES].to_numpy(dtype=np.float64)) / np.exp(k[0] * x + k[1] * np.abs(x))
        return score, conformal_threshold(b.cal_scores)
    return adjust


# ---------------------------------------------------------------- main

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {ds: prepare(ds) for ds in SETS}
    stats = {ds: condition_stats(df) for ds, df in frames.items()}
    p1 = {ds: b1_pairs(s) for ds, s in stats.items()}
    p3 = {ds: b3_pairs(s) for ds, s in stats.items()}
    for ds in SETS:
        print(f"[{ds}] {len(stats[ds])} healthy conditions, {len(p1[ds][0])} pairs; "
              f"speed ratio range {np.exp(np.abs(p1[ds][0])).max() if len(p1[ds][0]) else 1:.2f}", flush=True)
    rows, slopes = [], {}
    for g in sorted({group_of(d) for d in SETS}):
        src = [d for d in SETS if group_of(d) != g]
        x = np.concatenate([p1[d][0] for d in src]); w = np.concatenate([p1[d][3] for d in src])
        a = fit_slopes(x, np.concatenate([p1[d][1] for d in src]), w)
        c = fit_slopes(x, np.concatenate([p1[d][2] for d in src]), w)
        k = fit_b3(np.concatenate([p3[d][0] for d in src]), np.concatenate([p3[d][1] for d in src]),
                   np.concatenate([p3[d][2] for d in src]))
        slopes[g] = {"a": a.tolist(), "c": c.tolist(), "k": k.tolist()}
        for ds in [d for d in SETS if group_of(d) == g]:
            for name, adj in (("floor_v1.1", None), ("B1", adjust_b1(a, c)), ("B3", adjust_b3(k))):
                r = folds_of(ds, frames[ds], np.random.default_rng(0), adj)
                rows += [{**x_, "variant": name, "group": g} for x_ in r]
            print(f"[{g}:{ds}] done", flush=True)
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / "folds.csv", index=False, float_format="%.5g")
    (OUT / "slopes.json").write_text(json.dumps(slopes))
    summ = {v: summarise(d) for v, d in rows.groupby("variant")}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    report(summ)


def report(summ: dict) -> None:
    f = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    V = ["floor_v1.1", "B1", "B3"]
    L = ["# WP25-A: condition transfer of the healthy reference (notes/36)", "",
         "CG folds, leave-one-group-out. Oracle = SC over the same c ≠ R (true healthy reference at c).", "",
         "| set | oracle AUC | " + " | ".join(f"{v} AUC" for v in V) + " | oracle FA | "
         + " | ".join(f"{v} FA / worst" for v in V) + " |",
         "|---|---|" + "---|" * len(V) + "---|" + "---|" * len(V)]
    agg = {k: [] for k in ["oa", "of"] + [f"{v}_{m}" for v in V for m in ("auc", "fa", "fw")]}
    per_set_fa = {v: {} for v in V}
    for ds in SETS:
        o = summ["floor_v1.1"].get(ds, {}).get("SC_gap", {})
        cg = {v: summ[v].get(ds, {}).get("CG", {}) for v in V}
        if not cg["floor_v1.1"]:
            continue
        L.append(f"| {ds} | {f(o.get('auc_all'))} | " + " | ".join(f(cg[v].get("auc_all")) for v in V) + " | "
                 + f"{f(o.get('fa'))} | " + " | ".join(f"{f(cg[v].get('fa'))} / {f(cg[v].get('fa_worst'))}" for v in V) + " |")
        agg["oa"].append(o.get("auc_all", np.nan)); agg["of"].append(o.get("fa", np.nan))
        for v in V:
            agg[f"{v}_auc"].append(cg[v].get("auc_all", np.nan))
            agg[f"{v}_fa"].append(cg[v].get("fa", np.nan))
            agg[f"{v}_fw"].append(cg[v].get("fa_worst", np.nan))
            per_set_fa[v][ds] = cg[v].get("fa", np.nan)
    m = {k: float(np.nanmean(v)) for k, v in agg.items()}
    L.append(f"| **mean** | {f(m['oa'])} | " + " | ".join(f(m[f'{v}_auc']) for v in V) + f" | {f(m['of'])} | "
             + " | ".join(f"{f(m[f'{v}_fa'])} / {f(m[f'{v}_fw'])}" for v in V) + " |")
    L += ["", "## Gate (notes/36 §3)", ""]
    for v in ("B1", "B3"):
        g1 = m[f"{v}_fw"] <= 0.15
        g2 = m[f"{v}_auc"] >= m["floor_v1.1_auc"] - 0.01
        worse = [d for d in per_set_fa[v] if per_set_fa[v][d] > per_set_fa["floor_v1.1"][d] + 0.05]
        g3 = not worse
        L.append(f"- **{v}:** worst-unit FA {m[f'{v}_fw']:.3f} ≤ 0.15: {'yes' if g1 else 'no'}; "
                 f"AUC {m[f'{v}_auc']:.3f} ≥ {m['floor_v1.1_auc'] - 0.01:.3f}: {'yes' if g2 else 'no'}; "
                 f"no set FA worse by > 0.05: {'yes' if g3 else 'no ' + str(worse)} -> "
                 f"**{'PASS' if g1 and g2 and g3 else 'FAIL'}**")
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
