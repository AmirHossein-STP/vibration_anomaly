"""WP30 (notes/39): how much healthy data, at how many speeds, does v1.1.1 detection need?

Reference designs over each unit's speed levels (1, 2, 3 levels; adjacent or spanning),
pooled vs speed-local scorers, a healthy-minutes budget curve, the coverage curve
(distance to the nearest reference speed, inside vs outside the reference range) and
the abstain ratio r*.

Usage (box): python scripts/analysis/p5_coverage.py
Output: outputs/p5/wp30/{rows.csv, reference_minutes.csv, report.md, summary.json}
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from p4_baselines import prepare, reference_condition  # noqa: E402
from p4_v111 import SETS, cap, make_scorer, metrics  # noqa: E402

from wp5_cache import COT_REVS, FS, WIN  # noqa: E402

CACHE_DIR = Path("outputs/p4/cache2")
CACHE_MANIFEST = Path(__file__).with_name("p5_wp30_caches.json")
KEY = ["dataset", "unit", "condition"]
EXPECTED_OVERLAP = 243
INELIGIBLE = {"cwru", "dlr", "hust", "pu", "upm_c"}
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


def load_frozen(ds: str) -> pd.DataFrame:
    entry = json.loads(CACHE_MANIFEST.read_text())[ds]
    path = CACHE_DIR / entry["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"WP30 cache checksum mismatch: {path}")
    return pd.read_csv(path, dtype={"condition": str}, keep_default_na=False, na_values=[""], low_memory=False).copy()


def add_end_times(ds: str, h: pd.DataFrame) -> pd.DataFrame:
    # v2_cache.rows_of encodes the duration of phase-tracked windows in rpm.
    tracked = (h["varying_speed"].astype(int).eq(1) if "varying_speed" in h
               else pd.Series(ds == "ottawa_2018", index=h.index))
    length = pd.Series(WIN / FS, index=h.index)
    length.loc[tracked] = 60 * COT_REVS / h.loc[tracked, "rpm"]
    if not np.isfinite(length).all() or (length <= 0).any():
        raise ValueError(f"Invalid reference window duration in {ds}")
    return h.assign(end_s=h.t0 + length)


def acquisition_seconds(ref: pd.DataFrame) -> float:
    return float(ref.groupby("recording").end_s.max().sum())


def cut_seconds(ref: pd.DataFrame, seconds: float) -> pd.DataFrame:
    ends = ref.groupby("recording").end_s.max()
    deadlines = ends * (seconds / ends.sum())
    return ref[ref.end_s <= ref.recording.map(deadlines) + 1e-8]


def unit_rows(ds: str, u: str, d: pd.DataFrame, *, baseline_only: bool = False) -> list[dict]:
    h = add_end_times(ds, d[d.label == 0])
    f = d[d.label > 0]
    v = cond_speeds(h)
    levels = speed_levels(v)
    if len(levels) < 3:
        return []
    bases, speeds, available = [], [], []
    for lv in levels:
        hl = h[h.condition.isin(lv)]
        base = reference_condition(ds, hl)
        part = hl[hl.condition.isin(base) & (hl.half == 1)]
        if len(part) < MIN_REF:
            return []
        bases.append(base)
        speeds.append(float(np.median([v[c] for c in lv])))
        available.append(part)

    tests = {c: (cap(h[(h.condition == c) & (h.half == 2)]), cap(f[f.condition == c]))
             for c in v.index}
    out = []

    def evaluate(design, idx, references, experiment, frac, allocated):
        selected = pd.concat(references).sort_index()
        pooled_ref = cap(selected)
        if len(pooled_ref) < MIN_REF:
            return
        pooled = make_scorer(pooled_ref, mask=True)
        ref_speeds = [speeds[i] for i in idx]
        ref_conds = set.union(*(bases[i] for i in idx))
        minutes = [acquisition_seconds(ref) / 60 for ref in references]
        info = {"dataset": ds, "unit": u, "design": design, "experiment": experiment,
                "budget": frac, "n_levels": len(levels), "n_ref": len(pooled_ref),
                "ref_rpm": json.dumps(ref_speeds), "minutes_by_speed": json.dumps(minutes),
                "minutes_total": acquisition_seconds(selected) / 60,
                "allocated_minutes": allocated / 60}
        local_cache = {}
        for c in sorted(tests.keys() - ref_conds):
            vt = v[c]
            dist = np.abs(np.log(vt / np.asarray(ref_speeds)))
            row = {**info, "condition": c, "v_test": vt, "d": float(min(dist)),
                   "inside": bool(min(ref_speeds) <= vt <= max(ref_speeds))}
            neg, pos = tests[c]
            out.append({**row, "scorer": "pooled", **metrics(*pooled, neg, pos)})
            if len(idx) > 1 and experiment == "registered":
                near = tuple(sorted(np.argsort(dist)[:2]))
                if near not in local_cache:
                    local = pd.concat([cap(budget_cut(available[idx[j]], frac)) for j in near]).sort_index()
                    local_cache[near] = make_scorer(local, mask=True), len(local)
                scorer, n_local = local_cache[near]
                out.append({**row, "scorer": "local", "n_ref": n_local, **metrics(*scorer, neg, pos)})

    for design, kind in DESIGNS.items():
        if baseline_only and design != "D1-low":
            continue
        idx = pick(levels, kind)
        for frac in (BUDGETS if design in ("D1-low", "D2-span") and not baseline_only else (1.0,)):
            # Preserve the registered pooled cut across all source records.
            subset = h[h.condition.isin(set.union(*(bases[i] for i in idx))) & (h.half == 1)]
            selected = budget_cut(subset, frac)
            refs = [selected[selected.condition.isin(bases[i])] for i in idx]
            evaluate(design, idx, refs, "registered", frac, np.nan)

    if baseline_only:
        return out
    low, high = available[0], available[-1]
    records = set(low.recording) | set(high.recording)
    if h[h.recording.isin(records)].groupby("recording").condition.nunique().max() > 1:
        return out
    total = min(acquisition_seconds(low), 2 * acquisition_seconds(high))
    one = [cut_seconds(low, total)]
    two = [cut_seconds(ref, total / 2) for ref in (low, high)]
    if min(map(len, one + two)) >= MIN_REF:
        evaluate("D1-low", [0], one, "equal_time", np.nan, total)
        evaluate("D2-span", [0, len(levels) - 1], two, "equal_time", np.nan, total)
    return out


def worst_unit(rows: pd.DataFrame) -> pd.Series:
    """mean over sets of (mean over units of (max FA over the unit's test conditions))."""
    per_unit = rows.groupby(["dataset", "unit"]).fa.max()
    return per_unit.groupby("dataset").mean()


def set_means(rows: pd.DataFrame) -> dict:
    pu = rows.groupby(["dataset", "unit"]).agg(auc=("auc_all", "mean"), fa=("fa", "mean"), fw=("fa", "max"),
                                                recall=("recall_all", "mean"))
    ps = pu.groupby("dataset").mean()
    return {"auc": float(ps.auc.mean()), "fa": float(ps.fa.mean()), "fw": float(ps.fw.mean()), "recall": float(ps.recall.mean()),
            "sets": len(ps), "units": len(pu), "conditions": len(rows)}


def parity(rows: pd.DataFrame) -> tuple[int, int]:
    p2 = pd.read_csv("outputs/p4/v111/p2.csv")
    p2 = p2[(p2.features == "v1.1.1") & (p2.variant == "single")]
    mine = rows[(rows.design == "D1-low") & (rows.scorer == "pooled") & (rows.budget == 1.0)]
    expected = p2[~p2.dataset.isin(INELIGIBLE)]
    m = expected.merge(mine, on=KEY, how="left", suffixes=("_p2", ""), validate="one_to_one", indicator=True)
    missing = m.loc[m["_merge"] != "both", KEY]
    if not missing.empty:
        raise ValueError(f"Missing Phase 4 conditions: {missing.to_dict('records')}")
    if len(m) != EXPECTED_OVERLAP:
        raise ValueError(f"WP30 expected {EXPECTED_OVERLAP} baseline matches, found {len(m)}")
    ok = (m.n_neg == m.n_neg_p2) & (m.n_pos == m.n_pos_p2)
    for col in ("auc_all", "fa", "recall_all"):
        ok &= np.isclose(m[col], m[col + "_p2"], rtol=0, atol=1e-4, equal_nan=True)
    if not ok.all():
        raise ValueError(f"WP30 baseline mismatch on {m.loc[~ok, KEY].to_dict('records')}")
    return int(ok.sum()), len(m)


def paired_means(left, right):
    left, right = (x.set_index(KEY) for x in (left, right))
    if not left.index.is_unique or not right.index.is_unique:
        raise ValueError("Duplicate dataset, unit and condition in paired comparison")
    common = left.index.intersection(right.index)
    if common.empty:
        return None
    pair = [x.loc[common].reset_index() for x in (left, right)]
    if not pair[0][["n_neg", "n_pos"]].equals(pair[1][["n_neg", "n_pos"]]):
        raise ValueError("Different test windows on matched conditions")
    return [set_means(x) for x in pair]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-baseline", action="store_true", help="verify frozen inputs and Phase 4 parity only")
    args = parser.parse_args()
    rows = []
    for ds in SETS:
        df = prepare(ds, load_frozen, include_typing=False)
        for u, d in df.groupby("unit"):
            rows.extend(unit_rows(ds, u, d, baseline_only=args.check_baseline))
    rows = pd.DataFrame(rows)
    ok, n = parity(rows)
    print(f"parity D1-low vs notes/38 P2 single: {ok}/{n}", flush=True)
    if args.check_baseline:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT / "rows.csv", index=False, float_format="%.8g")
    full = rows[rows.budget == 1.0]
    summ = {"parity": [ok, n], "designs": {}, "budget": {}, "coverage": [], "abstain": {}, "paired": {}}
    L = ["# WP30: healthy-data requirement (notes/39)", "",
         f"Parity: D1-low pooled equals notes/38 P2 'single' on {ok}/{n} (unit, condition) pairs.", "",
         "## Designs (v1.1.1; mean over sets of unit means; worst = unit max over test conditions)", "",
         "| design | scorer | sets | conditions | AUC | FA | worst-unit FA | recall |", "|---|---|---|---|---|---|---|---|"]
    for design in DESIGNS:
        for sc in ("pooled", "local"):
            x = full[(full.design == design) & (full.scorer == sc)]
            if x.empty:
                continue
            s = set_means(x)
            summ["designs"][f"{design}:{sc}"] = s
            L.append(f"| {design} | {sc} | {s['sets']} | {s['conditions']} | {s['auc']:.3f} | {s['fa']:.3f} | {s['fw']:.3f} | {s['recall']:.3f} |")
    L += ["", "## Comparisons on shared test conditions", "",
          "Each row uses the same healthy and fault windows for both designs.", "",
          "| experiment | comparison | design | sets | units | conditions | AUC | FA | worst-unit FA | recall |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for experiment, subset, pairs in (
        ("registered", full, itertools.combinations(DESIGNS, 2)),
        ("equal_time", rows[rows.experiment == "equal_time"], [("D1-low", "D2-span")]),
    ):
        data = subset[subset.scorer == "pooled"]
        for left, right in pairs:
            pair = paired_means(data[data.design == left], data[data.design == right])
            name = f"{experiment}:{left}/{right}"
            summ["paired"][name] = dict(zip((left, right), pair)) if pair else {}
            if pair is None:
                L.append(f"| {experiment} | {left}/{right} | — | 0 | 0 | 0 | — | — | — | — |")
                continue
            for design, s in zip((left, right), pair):
                L.append(f"| {experiment} | {left}/{right} | {design} | {s['sets']} | {s['units']} | "
                         f"{s['conditions']} | {s['auc']:.3f} | {s['fa']:.3f} | {s['fw']:.3f} | {s['recall']:.3f} |")
    costs = (rows[rows.scorer == "pooled"]
             .drop_duplicates(["dataset", "unit", "experiment", "design", "budget"])
             [["dataset", "unit", "experiment", "design", "budget", "ref_rpm", "minutes_by_speed",
               "minutes_total", "allocated_minutes"]])
    costs.to_csv(OUT / "reference_minutes.csv", index=False)
    L += ["", "Acquisition time per unit and reference speed is in [reference_minutes.csv](reference_minutes.csv).",
          "Equal-time allocations include any trailing time shorter than a complete window."]
    L += ["", "Per set, worst-unit FA (pooled): D1-low / D2-adj / D2-span / D3", ""]
    for ds in sorted(full.dataset.unique()):
        vals = []
        for design in ("D1-low", "D2-adj", "D2-span", "D3"):
            x = full[(full.dataset == ds) & (full.design == design) & (full.scorer == "pooled")]
            vals.append(f"{x.groupby('unit').fa.max().mean():.3f}" if len(x) else "—")
        L.append(f"- {ds}: " + " / ".join(vals))
    L += ["", "## Budget (pooled; fraction of each reference record's first half, earliest windows kept)", "",
          "| design | budget | AUC | FA | worst-unit FA | recall |", "|---|---|---|---|---|---|"]
    for design in ("D1-low", "D2-span"):
        for b in BUDGETS:
            x = rows[(rows.design == design) & (rows.scorer == "pooled") & (rows.budget == b)]
            s = set_means(x)
            summ["budget"][f"{design}:{b}"] = s
            L.append(f"| {design} | {b:.2f} | {s['auc']:.3f} | {s['fa']:.3f} | {s['fw']:.3f} | {s['recall']:.3f} |")
    L += ["", "## Coverage curve (pooled scorer, all designs, full budget; units weighted equally)", "",
          "| nearest log-speed distance | inside range | n (unit, cond, design) | mean AUC | mean FA | FA 90th pct |",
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
