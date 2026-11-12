"""B4 (notes/37): an MLP that reads a unit's healthy reference (mu_i, log sd_i at
speed v_i) and predicts its healthy log-bin mean / sd at another speed v.
Healthy-only training on source bearings (Gaussian NLL), leave-one-group-out,
5 seeds; scored on p4_baselines' CG folds through the `adjust` hook.

Usage (box): python scripts/analysis/p4_b4.py [--seeds 0 1 2 3 4] [--steps 3000]
Output: outputs/p4/b4/{folds.csv, summary.json, report.md}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
from domain_adaptation.features.geofree import BIN_NAMES
from domain_adaptation.method import conformal_threshold, log_lines
from p4_baselines import folds_of, summarise
from p4_transfer import SETS, condition_stats, group_of, prepare, speed_x

OUT = Path("outputs/p4/b4")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NB = len(BIN_NAMES)
PAIRS_PER_BATCH, WIN_PER_PAIR = 64, 16
EMPTY_SD = 1e-4      # notes/37 §6: a bin with no energy at the reference resolution (sd ~ 1e-12)
STEPS = 500          # notes/37 §5: chosen on synthetic data only (more steps overfit the few source units)


class Net(nn.Module):
    def __init__(self, nb: int = NB, hidden: int = 256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2 * nb + 3, hidden), nn.GELU(), nn.Dropout(0.1),
                               nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 2 * nb))
        self.register_buffer("m_mu", torch.zeros(nb)); self.register_buffer("m_sd", torch.ones(nb))
        self.register_buffer("s_mu", torch.zeros(nb)); self.register_buffer("s_sd", torch.ones(nb))

    def forward(self, mu, logsd, logv, x):
        """mu, logsd: (n, nb) reference stats; logv: (n,) log(v_i/1000); x: (n,) log(v/v_i).
        Returns predicted (mu(v), logsd(v)); identical to the reference at x = 0."""
        inp = torch.cat([(mu - self.m_mu) / self.m_sd, (logsd - self.s_mu) / self.s_sd,
                         logv[:, None], x[:, None], x.abs()[:, None]], 1)
        d = self.f(inp) * x[:, None]
        dls = 3.0 * torch.tanh(d[:, NB:] / 3.0)        # |change of log sd| <= 3 (notes/37 §4)
        return mu + d[:, :NB], logsd + dls


class Source:
    """Healthy statistics of the training units, flattened for fast episode sampling."""

    def __init__(self, stats: list[dict]):
        by_unit: dict[str, list[dict]] = {}
        for s in stats:
            by_unit.setdefault(s["unit"], []).append(s)
        self.units = [cs for cs in by_unit.values() if len(cs) >= 2]
        for cs in self.units:
            for s in cs:
                s["L"] = log_lines(s["frame"][BIN_NAMES].to_numpy(dtype=np.float64)).astype(np.float32)
                v = pd.to_numeric(s["frame"].rpm, errors="coerce").to_numpy(dtype=np.float64)
                s["vw"] = np.where(np.isfinite(v) & (v > 0), v, s["v"]).astype(np.float32)
        allm = np.array([s["m"] for cs in self.units for s in cs])
        alls = np.array([s["s"] for cs in self.units for s in cs])
        self.norm = (allm.mean(0), allm.std(0) + 1e-6, alls.mean(0), alls.std(0) + 1e-6)

    def batch(self, rng):
        mu, ls, lv, x, L, M = [], [], [], [], [], []
        for _ in range(PAIRS_PER_BATCH):
            cs = self.units[rng.integers(len(self.units))]
            i, j = rng.choice(len(cs), 2, replace=False)
            si, sj = cs[i], cs[j]
            k = rng.integers(len(sj["L"]), size=WIN_PER_PAIR)
            mu.append(np.repeat(si["m"][None], WIN_PER_PAIR, 0)); ls.append(np.repeat(si["s"][None], WIN_PER_PAIR, 0))
            lv.append(np.full(WIN_PER_PAIR, np.log(si["v"] / 1000))); x.append(np.log(sj["vw"][k] / si["v"]))
            L.append(sj["L"][k])
            ok = (si["s"] > np.log(EMPTY_SD)) & (sj["s"] > np.log(EMPTY_SD))     # empty bins carry no signal
            M.append(np.repeat(ok[None].astype(np.float32), WIN_PER_PAIR, 0))
        t = lambda a: torch.as_tensor(np.concatenate(a), dtype=torch.float32, device=DEV)
        return t(mu), t(ls), t(lv), t(x), t(L), t(M)


def train(src: Source, seed: int, steps: int) -> Net:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net().to(DEV)
    for name, v in zip(("m_mu", "m_sd", "s_mu", "s_sd"), src.norm):
        getattr(net, name).copy_(torch.as_tensor(v, dtype=torch.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    net.train()
    for _ in range(steps):
        mu, ls, lv, x, L, M = src.batch(rng)
        pm, pl = net(mu, ls, lv, x)
        loss = ((0.5 * ((L - pm) / pl.exp()) ** 2 + pl) * M).sum(1).mean()
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite training loss (seed {seed})")
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    net.eval()
    return net


def adjust_b4(net: Net | None, mask: bool = False):
    """net None: zero correction (must equal v1.1; the sanity row). mask: bins empty in the
    reference (sd < EMPTY_SD) are left out of the max (notes/37 §6)."""
    def adjust(b, ref):
        v_ref = float(np.nanmedian(pd.to_numeric(ref.rpm, errors="coerce")))

        def score(f):
            L = log_lines(f[BIN_NAMES].to_numpy(dtype=np.float64))
            if net is None:
                mu, sd = b.mu[None], b.sd[None]
            else:
                x = speed_x(f, v_ref)
                n = len(f)
                with torch.no_grad():
                    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=DEV)
                    pm, pl = net(t(np.repeat(b.mu[None], n, 0)), t(np.repeat(np.log(b.sd)[None], n, 0)),
                                 t(np.full(n, np.log(v_ref / 1000))), t(x))
                mu, sd = pm.double().cpu().numpy(), np.exp(pl.double().cpu().numpy())
            z = (L - mu) / sd
            if mask:
                z = np.where((b.sd > EMPTY_SD)[None], z, -np.inf)
            return z.max(1)
        return score, conformal_threshold(b.cal_scores)
    return adjust


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {ds: prepare(ds) for ds in SETS}
    stats = {ds: condition_stats(df) for ds, df in frames.items()}
    rows = []
    # sanity: zero correction == v1.1 on every set
    for ds in SETS:
        f0 = pd.DataFrame(folds_of(ds, frames[ds], np.random.default_rng(0)))
        f1 = pd.DataFrame(folds_of(ds, frames[ds], np.random.default_rng(0), adjust_b4(None)))
        cg0, cg1 = f0[f0.fold == "CG"], f1[f1.fold == "CG"]
        if len(cg0) and not np.allclose(cg0[["auc_all", "fa"]].to_numpy(float), cg1[["auc_all", "fa"]].to_numpy(float),
                                        equal_nan=True):
            raise SystemExit(f"sanity FAILED on {ds}: zero-correction B4 differs from v1.1")
        rows += [{**r, "variant": "floor_v1.1", "seed": -1} for r in f0.to_dict("records")]
        rows += [{**r, "variant": "floor_mask", "seed": -1}
                 for r in folds_of(ds, frames[ds], np.random.default_rng(0), adjust_b4(None, mask=True))]
    print("sanity PASS: zero correction reproduces v1.1 on all sets", flush=True)
    for g in sorted({group_of(d) for d in SETS}):
        src = Source([s for d in SETS if group_of(d) != g for s in stats[d]])
        for seed in a.seeds:
            net = train(src, seed, a.steps)
            for ds in [d for d in SETS if group_of(d) == g]:
                for name, msk in (("B4", False), ("B4_mask", True)):
                    r = folds_of(ds, frames[ds], np.random.default_rng(0), adjust_b4(net, msk))
                    rows += [{**x, "variant": name, "seed": seed, "group": g} for x in r]
        print(f"[{g}] trained on {len(src.units)} source units x {len(a.seeds)} seeds", flush=True)
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / "folds.csv", index=False, float_format="%.5g")
    summ = {v: {s: summarise(d) for s, d in rows[rows.variant == v].groupby("seed")}
            for v in ("floor_v1.1", "floor_mask", "B4", "B4_mask")}
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    report(summ)


def report(summ: dict) -> None:
    """Per set: CG AUC and FA / worst-unit FA, mean over seeds; gate for B4 (vs v1.1) and,
    reported apart, B4_mask (vs floor_mask)."""
    b3 = json.loads(Path("outputs/p4/wp25/summary.json").read_text()).get("B3", {})
    V = ["floor_v1.1", "floor_mask", "B4", "B4_mask"]
    f = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    oracle = next(iter(summ["floor_v1.1"].values()))

    def cg(v, ds, k):
        vals = [s[ds]["CG"][k] for s in summ[v].values() if ds in s and "CG" in s[ds]]
        return float(np.mean(vals)) if vals else np.nan

    L = ["# B4: reference-reading speed transfer (notes/37)", "",
         "CG folds, leave-one-group-out; B4 rows are means over seeds 0-4. Oracle = SC over c ≠ R. "
         "B3 from notes/36. *_mask: bins empty in the reference left out of the max (notes/37 §6).", "",
         "| set | oracle AUC | " + " | ".join(f"{v} AUC" for v in V) + " | B3 AUC | "
         + " | ".join(f"{v} FA / worst" for v in V) + " | B3 FA / worst |",
         "|---|---|" + "---|" * len(V) + "---|" + "---|" * len(V) + "---|"]
    agg: dict[str, list] = {}
    sets = [ds for ds in SETS if ds in oracle and "CG" in oracle[ds]]
    for ds in sets:
        o = oracle[ds].get("SC_gap", {})
        c3 = b3.get(ds, {}).get("CG", {})
        L.append(f"| {ds} | {f(o.get('auc_all'))} | " + " | ".join(f(cg(v, ds, 'auc_all')) for v in V)
                 + f" | {f(c3.get('auc_all'))} | "
                 + " | ".join(f"{f(cg(v, ds, 'fa'))} / {f(cg(v, ds, 'fa_worst'))}" for v in V)
                 + f" | {f(c3.get('fa'))} / {f(c3.get('fa_worst'))} |")
        for v in V:
            for k in ("auc_all", "fa", "fa_worst"):
                agg.setdefault(f"{v}:{k}", []).append(cg(v, ds, k))
        for k in ("auc_all", "fa", "fa_worst"):
            agg.setdefault(f"B3:{k}", []).append(c3.get(k, np.nan))
        agg.setdefault("oracle", []).append(o.get("auc_all", np.nan))
    M = {k: float(np.nanmean(v)) for k, v in agg.items()}
    L.append(f"| **mean** | {f(M['oracle'])} | " + " | ".join(f(M[f'{v}:auc_all']) for v in V)
             + f" | {f(M['B3:auc_all'])} | " + " | ".join(f"{f(M[f'{v}:fa'])} / {f(M[f'{v}:fa_worst'])}" for v in V)
             + f" | {f(M['B3:fa'])} / {f(M['B3:fa_worst'])} |")
    seed_auc = [np.nanmean([s[ds]["CG"]["auc_all"] for ds in sets]) for s in summ["B4"].values()]
    seed_fw = [np.nanmean([s[ds]["CG"]["fa_worst"] for ds in sets]) for s in summ["B4"].values()]
    L += ["", f"B4 seed sd: AUC {np.std(seed_auc):.3f}, worst-unit FA {np.std(seed_fw):.3f}.", "",
          "## Gate (notes/36 §3, notes/37 §2)", ""]
    for v, base in (("B4", "floor_v1.1"), ("B4_mask", "floor_mask")):
        g1 = M[f"{v}:fa_worst"] <= 0.15
        g2 = M[f"{v}:auc_all"] >= M[f"{base}:auc_all"] - 0.01
        worse = [ds for ds in sets if cg(v, ds, "fa") > cg(base, ds, "fa") + 0.05]
        tag = "pre-registered" if v == "B4" else "reported, vs floor_mask"
        L.append(f"- **{v}** ({tag}): worst FA {M[f'{v}:fa_worst']:.3f} ≤ 0.15 {'yes' if g1 else 'no'}; "
                 f"AUC {M[f'{v}:auc_all']:.3f} ≥ {M[f'{base}:auc_all'] - 0.01:.3f} {'yes' if g2 else 'no'}; "
                 f"no set FA worse by > 0.05: {'yes' if not worse else 'no ' + str(worse)} -> "
                 f"**{'PASS' if g1 and g2 and not worse else 'FAIL'}**")
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
