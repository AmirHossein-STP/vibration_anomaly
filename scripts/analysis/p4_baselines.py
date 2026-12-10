"""WP21: method v1.1 (geometry-free max z against the unit's own healthy
reference, conformal threshold at alpha 0.10) on the Phase 4 bank sets, in the
same-condition (SC) and condition-gap (CG) folds of notes/34 §2.

Positives: all faults (notes/33 §1), and separately race (1,2,5,6,7) and
ball/cage (3,4). Metrics per (unit, condition), then mean over conditions, units,
sets. The SC - CG gap uses the same conditions c != R.

Usage (box): python scripts/analysis/p4_baselines.py
Output: outputs/p4/wp21/{folds.csv, summary.json, report.md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from domain_adaptation.features.geofree import BIN_NAMES
from domain_adaptation.method import LINES, conformal_threshold, default_groups, fit_baseline
from p4_cache import BANK_SETS, GEOMETRY, load_p4
from v2_cache import load_v2

ORIGINAL = ["cwru", "pu", "hust", "ottawa_2018"]       # CG rules: notes/34 §4
R_FIXED = {"cwru": {"1730"}, "pu": {"N09_M07_F10"}, "hust": {"0W"}}

OUT = Path("outputs/p4/wp21")
CAP = 3000
RACE, BC = (1, 2, 5, 6, 7), (3, 4)
MIN_REF = 9           # windows: the conformal minimum at alpha 0.10 (notes/34 §3 A1)


def num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def prepare_original(ds: str, loader=None) -> pd.DataFrame:
    df = loader(ds) if loader else load_v2(ds, fset="geofree")
    df["unit"] = df["unit"].map(lambda u: f"hust/{u}") if ds == "hust" else f"{ds}/rig"
    df["recording"] = df["recording"].astype(str)
    df["condition"] = df["condition"].astype(str)
    df["load_n"] = np.nan
    df["speed"] = num(df["rpm"]) if ds != "pu" else df["condition"].str[1:3].astype(float) * 100
    df["position"] = ""
    return halves(ds, df)


def halves(ds: str, df: pd.DataFrame) -> pd.DataFrame:
    dur = df.groupby("recording").t0.transform("max") + 1.0
    mid = dur / 2
    df["half"] = np.where(df.t0 + 1.0 <= mid, 1, np.where(df.t0 >= mid, 2, 0))
    if ds in ("sqv", "mafaulda", "ottawa_2018"):   # measured-speed tertiles of each unit's healthy range
        df["condition"] = ""
        for u, d in df.groupby("unit"):
            h = d[d.label == 0].rpm
            lo, hi = np.percentile(h, [1, 99])
            edges = [lo + (hi - lo) / 3, lo + 2 * (hi - lo) / 3]
            tt = np.digitize(d.rpm, edges)
            df.loc[d.index, "condition"] = np.array(["T1_low", "T2_mid", "T3_high"])[tt]
            df.loc[d.index, "speed"] = tt
    return df


def prepare(ds: str, loader=None, *, include_typing: bool = True) -> pd.DataFrame:
    """loader(ds) -> raw window frame replaces the v1.1 geofree cache (notes/38: geofree2)."""
    if ds in ORIGINAL:
        return prepare_original(ds, loader)
    df = loader(ds) if loader else load_p4(ds)
    if include_typing and ds in GEOMETRY:      # physics lines on the same windows, for v1.1 typing
        lines = load_p4(ds, "cpw")[["recording", "win", *LINES]]
        df = df.merge(lines, on=["recording", "win"], how="left", validate="one_to_one")
    df["load_n"] = num(df.get("load", np.nan))
    df["speed"] = num(df["rpm_nominal"])
    # split each healthy record in time: first half reference, second half held out (notes/34 §2, §3 A2)
    return halves(ds, df)


def reference_condition(ds: str, h: pd.DataFrame) -> set:
    """R: the lowest nominal speed, ties the lowest load (Saarland: and position A)."""
    if ds in R_FIXED:
        return R_FIXED[ds]
    c = h.groupby("condition").agg(speed=("speed", "first"), load=("load_n", "first"),
                                   pos=("position", "first")).reset_index()
    c = c[c.speed == c.speed.min()]
    if c.load.notna().any():
        c = c[c.load == c.load.min()]
    if ds == "saarland":
        c = c[c.pos.astype(str) == "A"]
    return set(c.condition)


def cap(f: pd.DataFrame, rng) -> pd.DataFrame:
    return f if len(f) <= CAP else f.iloc[np.sort(rng.choice(len(f), CAP, replace=False))]


def auc(neg, pos):
    if len(neg) == 0 or len(pos) == 0:
        return np.nan
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def score_fold(ref: pd.DataFrame, neg: pd.DataFrame, pos: pd.DataFrame, rng, adjust=None) -> dict | None:
    """v1.1 on one fold. `adjust(baseline, ref) -> (score_fn(frame) -> scores, threshold)` replaces
    the scorer and threshold (WP25 transfer variants, notes/36); None = v1.1."""
    ref, neg, pos = cap(ref, rng), cap(neg, rng), cap(pos, rng)
    if len(ref) < MIN_REF:
        return None
    X = lambda f: f[BIN_NAMES].to_numpy(dtype=np.float64)
    groups = default_groups(ref.recording.astype(str).to_numpy(), ref.t0.to_numpy())
    b = fit_baseline(X(ref), groups)
    thr = conformal_threshold(b.cal_scores)
    score = lambda f: b.score(X(f))
    if adjust is not None:
        score, thr = adjust(b, ref)
    sn = score(neg) if len(neg) else np.zeros(0)
    sp = score(pos) if len(pos) else np.zeros(0)
    lab = pos.label.to_numpy()
    typ = {}
    if LINES[0] in ref and ref[LINES].notna().all().all() and len(pos):
        bl = fit_baseline(ref[LINES].to_numpy(dtype=np.float64), groups)
        det = (sp > thr) & np.isin(lab, (1, 2))
        pred = bl.typing(pos[LINES].to_numpy(dtype=np.float64)[det]) if det.any() else np.zeros(0, int)
        for c, name in ((1, "ir"), (2, "or")):
            m = lab[det] == c
            typ[f"typ_{name}_n"] = int(m.sum())
            typ[f"typ_{name}_ok"] = int((pred[m] == c).sum())
    r = {"n_ref": len(ref), "n_neg": len(neg), "n_pos": len(pos), "thr": thr, **typ,
         "fa": float((sn > thr).mean()) if len(sn) else np.nan,
         "auc_all": auc(sn, sp), "auc_race": auc(sn, sp[np.isin(lab, RACE)]), "auc_bc": auc(sn, sp[np.isin(lab, BC)]),
         "recall_all": float((sp > thr).mean()) if len(sp) else np.nan}
    return r


def folds_of(ds: str, df: pd.DataFrame, rng, adjust=None, adjust_sc: bool = False) -> list[dict]:
    rows = []
    for u, d in df.groupby("unit"):
        h, f = d[d.label == 0], d[d.label > 0]
        if h.empty:
            continue
        R = reference_condition(ds, h)
        conds = sorted(set(d.condition))
        ref_cg = h[h.condition.isin(R) & (h.half == 1)]
        for c in conds:
            hc, fc = h[h.condition == c], f[f.condition == c]
            neg = hc[hc.half == 2]
            base = {"dataset": ds, "unit": u, "condition": c, "is_R": c in R}
            sc = score_fold(hc[hc.half == 1], neg, fc, rng, adjust if adjust_sc else None)
            rows.append({**base, "fold": "SC", **(sc or {"skipped": "reference too small"})})
            if c not in R:
                cg = score_fold(ref_cg, neg, fc, rng, adjust)
                rows.append({**base, "fold": "CG", **(cg or {"skipped": "reference too small"})})
    return rows


def summarise(rows: pd.DataFrame) -> dict:
    out = {}
    for ds, d in rows.groupby("dataset"):
        s = {}
        for name, sel in {"SC_all": d.fold == "SC", "SC_gap": (d.fold == "SC") & ~d.is_R, "CG": d.fold == "CG"}.items():
            x = d[sel]
            if x.empty:
                continue
            per_unit = x.groupby("unit").agg(auc_all=("auc_all", "mean"), auc_race=("auc_race", "mean"),
                                             auc_bc=("auc_bc", "mean"), fa=("fa", "mean"), fa_worst=("fa", "max"),
                                             recall=("recall_all", "mean"), n_cond=("condition", "nunique"))
            s[name] = {k: float(per_unit[k].mean()) for k in per_unit.columns}
            if "typ_ir_n" in x:      # balanced accuracy over IR/OR, pooled over the folds of the set
                acc = [x[f"typ_{c}_ok"].sum() / x[f"typ_{c}_n"].sum() for c in ("ir", "or") if x[f"typ_{c}_n"].sum() > 0]
                s[name]["typing_bacc"] = float(np.mean(acc)) if acc else float("nan")
                s[name]["typing_classes"] = len(acc)
        out[ds] = s
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in BANK_SETS + ORIGINAL:
        df = prepare(ds)
        r = folds_of(ds, df, np.random.default_rng(0))
        print(f"[{ds}] {len(r)} folds ({sum('skipped' in x for x in r)} skipped)", flush=True)
        rows += r
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / "folds.csv", index=False, float_format="%.5g")
    summ = summarise(rows)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    f = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    L = ["# WP21: method v1.1 on the Phase 4 bank (notes/34 §2)", "",
         "Generated by `scripts/analysis/p4_baselines.py`. Mean over conditions, then units.", "",
         "| set | SC AUC (all c) | SC AUC (c≠R) | CG AUC | SC−CG | race AUC CG | ball/cage AUC CG | FA SC | FA CG | worst-unit FA CG | typing SC | typing CG |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    agg = {k: [] for k in ("sa", "sg", "cg", "fs", "fc", "fw")}
    for ds in BANK_SETS + ORIGINAL:
        if ds == ORIGINAL[0]:
            m_new = {k: (float(np.mean(v)) if v else np.nan) for k, v in agg.items()}
            L.append(f"| **mean, new sets** | {f(m_new['sa'])} | {f(m_new['sg'])} | {f(m_new['cg'])} | "
                     f"{f(m_new['sg'] - m_new['cg'])} | | | {f(m_new['fs'])} | {f(m_new['fc'])} | {f(m_new['fw'])} | | |")
            L.append("| *original sets (notes/34 §4)* | | | | | | | | | | | |")
        s = summ.get(ds, {})
        sa, sg, cg = s.get("SC_all", {}), s.get("SC_gap", {}), s.get("CG", {})
        gap = (sg.get("auc_all", np.nan) - cg.get("auc_all", np.nan)) if sg and cg else np.nan
        L.append(f"| {ds} | {f(sa.get('auc_all'))} | {f(sg.get('auc_all'))} | {f(cg.get('auc_all'))} | {f(gap)} | "
                 f"{f(cg.get('auc_race'))} | {f(cg.get('auc_bc'))} | {f(sa.get('fa'))} | {f(cg.get('fa'))} | "
                 f"{f(cg.get('fa_worst'))} | {f(sa.get('typing_bacc'))} ({sa.get('typing_classes', 0)}) | "
                 f"{f(cg.get('typing_bacc'))} ({cg.get('typing_classes', 0)}) |")
        for k, v in (("sa", sa.get("auc_all")), ("sg", sg.get("auc_all")), ("cg", cg.get("auc_all")),
                     ("fs", sa.get("fa")), ("fc", cg.get("fa")), ("fw", cg.get("fa_worst"))):
            if v is not None and not np.isnan(v):
                agg[k].append(v)
    m = {k: (float(np.mean(v)) if v else np.nan) for k, v in agg.items()}
    L.append(f"| **mean, all sets** | {f(m['sa'])} | {f(m['sg'])} | {f(m['cg'])} | {f(m['sg'] - m['cg'])} | | | "
             f"{f(m['fs'])} | {f(m['fc'])} | {f(m['fw'])} | | |")
    L += ["", "Typing: v1.1 physics typing (which race's lines rose most) on detected IR/OR windows, balanced "
          "accuracy pooled over folds; (k) = classes present. Only sets with catalogued geometry."]
    L += ["", f"Folds: {len(rows)}; skipped (reference < {MIN_REF} windows): {int(rows.get('skipped', pd.Series()).notna().sum())}."]
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
