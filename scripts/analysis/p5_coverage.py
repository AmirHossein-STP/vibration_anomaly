"""WP30 (notes/39): how much healthy data, at how many speeds, does v1.1.1 detection need?

Reference designs over each unit's speed levels (1, 2, 3 levels; adjacent or spanning),
pooled vs speed-local scorers, a healthy-minutes budget curve, the coverage curve
(distance to the nearest reference speed, inside vs outside the reference range) and
the abstain ratio r*.

Usage (box): python scripts/analysis/p5_coverage.py
Output: outputs/p5/wp30/{rows.csv, report.md, summary.json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from p4_baselines import prepare, reference_condition  # noqa: E402
from p4_v111 import SETS, cap, loader2, make_scorer, metrics  # noqa: E402

OUT = Path("outputs/p5/wp30")
LEVEL_TOL = 1.02
MIN_REF = 9
DESIGNS = {"D1-low": "low", "D1-mid": "mid", "D1-high": "high", "D2-adj": "adj", "D2-span": "span", "D3": "three"}
BUDGETS = (0.25, 0.5, 1.0)
D_BINS = [0, 0.05, 0.1, 0.2, 0.4, 0.7, np.inf]
RATIOS = (1.05, 1.1, 1.2, 1.3, 1.5, 2.0, 3.0)


def cond_speeds(h: pd.DataFrame) -> pd.Series:
    return h.groupby("condition").rpm.apply(lambda r: float(np.nanmedian(pd.to_numeric(r, errors="coerce"))))


def speed_levels(v: pd.Series) -> list[list[str]]:
    """Conditions grouped into speed levels: consecutive speeds within LEVEL_TOL of the level's first."""
    v = v.dropna().sort_values()
    levels, cur, first = [], [], None
    for c, s in v.items():
        if first is None or s <= first * LEVEL_TOL:
            cur.append(c)
            first = s if first is None else first
        else:
            levels.append(cur)
            cur, first = [c], s
    if cur:
        levels.append(cur)
    return levels


def pick(levels: list, kind: str) -> list[int]:
    k = len(levels)
    mid = k // 2
    return {"low": [0], "mid": [mid], "high": [k - 1], "adj": [0, 1], "span": [0, k - 1],
            "three": sorted({0, mid, k - 1})}[kind]


def budget_cut(f: pd.DataFrame, frac: float) -> pd.DataFrame:
    if frac >= 1.0:
        return f
    rank = f.groupby("recording").t0.rank(method="first")
    n = f.groupby("recording").t0.transform("size")
    return f[rank <= np.ceil(frac * n)]


def unit_rows(ds: str, u: str, d: pd.DataFrame) -> list[dict]:
    h, f = d[d.label == 0], d[d.label > 0]
    v = cond_speeds(h)
    levels = speed_levels(v)
    if len(levels) < 3:
        return []
    base = []            # per level: (base conditions, level speed)
    for lv in levels:
        hl = h[h.condition.isin(lv)]
        b = reference_condition(ds, hl)
        if len(hl[hl.condition.isin(b) & (hl.half == 1)]) < MIN_REF:
            return []
        base.append((set(b), float(np.median([v[c] for c in lv]))))
    out = []
    for design, kind in DESIGNS.items():
        idx = pick(levels, kind)
        ref_conds = set().union(*[base[i][0] for i in idx])
        ref_speeds = [base[i][1] for i in idx]
        for frac in (BUDGETS if design in ("D1-low", "D2-span") else (1.0,)):
            refs = {i: cap(budget_cut(h[h.condition.isin(base[i][0]) & (h.half == 1)], frac)) for i in idx}
            pooled_ref = cap(budget_cut(h[h.condition.isin(ref_conds) & (h.half == 1)], frac))
            if len(pooled_ref) < MIN_REF:
                continue
            pooled = make_scorer(pooled_ref, mask=True)
            local_cache: dict[tuple, tuple] = {}
            for c in sorted(set(d.condition) - ref_conds):
                if c not in v.index:
                    continue
                vt = v[c]
                dist = [abs(np.log(vt / s)) for s in ref_speeds]
                near = tuple(sorted(np.argsort(dist)[:2]))
                if near not in local_cache:
                    lref = pd.concat([refs[idx[j]] for j in near]).sort_index()
                    local_cache[near] = make_scorer(lref, mask=True) if len(idx) > 1 else pooled
                neg = cap(h[(h.condition == c) & (h.half == 2)])
                pos = cap(f[f.condition == c])
                base_row = {"dataset": ds, "unit": u, "condition": c, "design": design, "budget": frac,
                            "n_levels": len(levels), "v_test": vt, "d": float(min(dist)),
                            "inside": bool(min(ref_speeds) <= vt <= max(ref_speeds)), "n_ref": len(pooled_ref)}
                out.append({**base_row, "scorer": "pooled", **metrics(*pooled, neg, pos)})
                if len(idx) > 1:
                    out.append({**base_row, "scorer": "local", **metrics(*local_cache[near], neg, pos)})
    return out


def worst_unit(rows: pd.DataFrame) -> pd.Series:
    """mean over sets of (mean over units of (max FA over the unit's test conditions))."""
    per_unit = rows.groupby(["dataset", "unit"]).fa.max()
    return per_unit.groupby("dataset").mean()


def set_means(rows: pd.DataFrame) -> dict:
    pu = rows.groupby(["dataset", "unit"]).agg(auc=("auc_all", "mean"), fa=("fa", "mean"), fw=("fa", "max"))
    ps = pu.groupby("dataset").mean()
    return {"auc": float(ps.auc.mean()), "fa": float(ps.fa.mean()), "fw": float(ps.fw.mean()), "sets": len(ps)}


def parity(rows: pd.DataFrame) -> tuple[int, int]:
    p2 = pd.read_csv("outputs/p4/v111/p2.csv")
    p2 = p2[(p2.features == "v1.1.1") & (p2.variant == "single")]
    mine = rows[(rows.design == "D1-low") & (rows.scorer == "pooled") & (rows.budget == 1.0)]
    m = mine.merge(p2, on=["dataset", "unit", "condition"], suffixes=("", "_p2"))
    tol = dict(rtol=0, atol=1e-4, equal_nan=True)      # p2.csv is written with 5 significant digits
    ok = np.isclose(m.auc_all, m.auc_all_p2, **tol) & np.isclose(m.fa, m.fa_p2, **tol)
    return int(ok.sum()), len(m)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in SETS:
        df = prepare(ds, loader2)
        n0 = len(rows)
        for u, d in df.groupby("unit"):
            rows += unit_rows(ds, u, d)
        print(f"[{ds}] {len(rows) - n0} rows", flush=True)
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / "rows.csv", index=False, float_format="%.5g")
    ok, n = parity(rows)
    print(f"parity D1-low vs notes/38 P2 single: {ok}/{n}", flush=True)
    if ok != n:
        raise SystemExit("parity FAILED")
    full = rows[rows.budget == 1.0]
    summ = {"parity": [ok, n], "designs": {}, "budget": {}, "coverage": [], "abstain": {}}
    L = ["# WP30: healthy-data requirement (notes/39)", "",
         f"Parity: D1-low pooled equals notes/38 P2 'single' on {ok}/{n} (unit, condition) pairs.", "",
         "## Designs (v1.1.1; mean over sets of unit means; worst = unit max over test conditions)", "",
         "| design | scorer | sets | AUC | FA | worst-unit FA |", "|---|---|---|---|---|---|"]
    for design in DESIGNS:
        for sc in ("pooled", "local"):
            x = full[(full.design == design) & (full.scorer == sc)]
            if x.empty:
                continue
            s = set_means(x)
            summ["designs"][f"{design}:{sc}"] = s
            L.append(f"| {design} | {sc} | {s['sets']} | {s['auc']:.3f} | {s['fa']:.3f} | {s['fw']:.3f} |")
    L += ["", "Per set, worst-unit FA (pooled): D1-low / D2-adj / D2-span / D3", ""]
    for ds in sorted(full.dataset.unique()):
        vals = []
        for design in ("D1-low", "D2-adj", "D2-span", "D3"):
            x = full[(full.dataset == ds) & (full.design == design) & (full.scorer == "pooled")]
            vals.append(f"{x.groupby('unit').fa.max().mean():.3f}" if len(x) else "—")
        L.append(f"- {ds}: " + " / ".join(vals))
    L += ["", "## Budget (pooled; fraction of each reference record's first half, earliest windows kept)", "",
          "| design | budget | AUC | FA | worst-unit FA |", "|---|---|---|---|---|"]
    for design in ("D1-low", "D2-span"):
        for b in BUDGETS:
            x = rows[(rows.design == design) & (rows.scorer == "pooled") & (rows.budget == b)]
            s = set_means(x)
            summ["budget"][f"{design}:{b}"] = s
            L.append(f"| {design} | {b:.2f} | {s['auc']:.3f} | {s['fa']:.3f} | {s['fw']:.3f} |")
    L += ["", "## Coverage curve (pooled scorer, all designs, full budget; units weighted equally)", "",
          "| d = min |log(v_test/v_ref)| | inside range | n (unit, cond, design) | mean AUC | mean FA | FA 90th pct |",
          "|---|---|---|---|---|---|"]
    pooled = full[full.scorer == "pooled"].copy()
    pooled["dbin"] = pd.cut(pooled.d, D_BINS, right=False)
    for (dbin, inside), x in pooled.groupby(["dbin", "inside"], observed=True):
        w = 1.0 / x.groupby(["dataset", "unit"]).fa.transform("size")
        mfa = float(np.average(x.fa.fillna(0), weights=w))
        auc_ok = x.auc_all.notna()
        mauc = float(np.average(x.auc_all[auc_ok], weights=w[auc_ok])) if auc_ok.any() else np.nan
        summ["coverage"].append({"d": str(dbin), "inside": bool(inside), "n": len(x), "auc": mauc, "fa": mfa,
                                 "fa90": float(np.nanpercentile(x.fa, 90))})
        L.append(f"| {dbin} | {'yes' if inside else 'no'} | {len(x)} | {mauc:.3f} | {mfa:.3f} | "
                 f"{np.nanpercentile(x.fa, 90):.3f} |")
    out_rows = pooled[~pooled.inside]
    r_star = None
    L += ["", "## Abstain ratio r* (outside-range test speeds within ×r of the nearest reference)", "",
          "| r | n | mean over sets of worst-unit FA |", "|---|---|---|"]
    for r in RATIOS:
        x = out_rows[out_rows.d <= np.log(r)]
        if x.empty:
            continue
        val = float(worst_unit(x).mean())
        summ["abstain"][str(r)] = val
        L.append(f"| {r} | {len(x)} | {val:.3f} |")
        if val <= 0.10:
            r_star = r
    summ["r_star"] = r_star
    L += ["", f"**r* = {r_star}** (largest ratio with worst-unit FA ≤ 0.10; None = no ratio qualifies).", "",
          "Fraction of test conditions abstained under r* (pooled, full budget): D1-low / D2-span / D3", ""]
    for ds in sorted(full.dataset.unique()):
        fr = []
        for design in ("D1-low", "D2-span", "D3"):
            x = pooled[(pooled.dataset == ds) & (pooled.design == design)]
            ab = (~x.inside) & (x.d > np.log(r_star if r_star else 1.0))
            fr.append(f"{ab.mean():.2f}" if len(x) else "—")
        L.append(f"- {ds}: " + " / ".join(fr))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
