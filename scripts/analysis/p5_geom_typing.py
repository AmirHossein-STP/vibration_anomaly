"""WP32: Geometry-Aligned Multi-Band + Transplant Zero-Shot Fault Typing.

Uses X_geom (7 bands x 17 fault-order features) from outputs/p5/bank_v1/,
computed strictly as z-scores against each target unit's own healthy baseline.
Evaluates strict Leave-One-Group-Out (LOGO) across all 6 geometry-known groups
(cwru, paderborn, sqv_hr+mafaulda_hr, mfpt, dirg_hr_full, sdust_hr_full)
in both Same-Condition (SC) and Condition-Gap (CG) regimes.

Compares:
  1. v1.1_physics:      band-0 max-z per family (IR, OR, Ball, Cage)
  2. v1.2_mb_physics:   multi-band top2-z per family (zero learning)
  3. geom_logreg:       class-balanced L2 LogisticRegression on 80 aligned features
  4. geom_cos_mlp:      Cosine-Prototype MLP + SupCon (5 seeds)
  5. wp32c_transplant:  Target-calibrated prototypes from source residuals transplanted
                        onto the target unit's own healthy z-distribution

Usage:
    python scripts/analysis/p5_geom_typing.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
warnings.filterwarnings("ignore", message="A single label was found")

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

from domain_adaptation.features.physics_v2 import FAMILIES, V2_NAMES  # noqa: E402
from p4_baselines import reference_condition  # noqa: E402
from p4_v111 import cap  # noqa: E402
from p5_bank_parity import PARITY_MAP, prepare_meta  # noqa: E402

BANK_DIR = Path("outputs/p5/bank_v1")
OUT_DIR = Path("outputs/p5/wp32_geom_typing")
GEOM_SETS = ["cwru", "paderborn", "sqv_hr", "mafaulda_hr", "mfpt", "dirg_hr_full", "sdust_hr_full"]

IDX_IR = [V2_NAMES.index(n) for n in FAMILIES["inner"]]
IDX_OR = [V2_NAMES.index(n) for n in FAMILIES["outer"]]
IDX_BALL = [V2_NAMES.index(n) for n in FAMILIES["ball"]]
IDX_CAGE = [V2_NAMES.index(n) for n in FAMILIES["cage"]]
FAM_IDXS = [IDX_IR, IDX_OR, IDX_BALL, IDX_CAGE]
CLASS_NAMES = {1: "IR", 2: "OR", 3: "Ball", 4: "Cage"}

IDX_BPFO1 = V2_NAMES.index("bpfo_h1")
IDX_BPFO2 = V2_NAMES.index("bpfo_h2")
IDX_BPFI1 = V2_NAMES.index("bpfi_h1")
IDX_BPFI2 = V2_NAMES.index("bpfi_h2")
IDX_SB_M1 = V2_NAMES.index("bpfi_sb_m1")
IDX_SB_P1 = V2_NAMES.index("bpfi_sb_p1")
IDX_BSF1 = V2_NAMES.index("bsf_h1")
IDX_BSF2 = V2_NAMES.index("bsf_h2")
IDX_FTF1 = V2_NAMES.index("ftf_h1")
IDX_FTF2 = V2_NAMES.index("ftf_h2")


def extract_80_features(z_mb: np.ndarray) -> np.ndarray:
    """z_mb: (N, B_active, 17) z-scores relative to unit's healthy baseline -> (N, 80)."""
    N, B, D = z_mb.shape
    z_clip = np.clip(z_mb, -5.0, 30.0)
    z_b0 = z_clip[:, 0, :]                                # (N, 17)
    z_max = np.max(z_clip, axis=1)                        # (N, 17)
    z_mean = np.mean(z_clip, axis=1)                      # (N, 17)
    if B >= 2:
        z_top2 = np.partition(z_clip, -2, axis=1)[:, -2, :]
    else:
        z_top2 = z_max

    # 12 physics contrast features from z_top2 (robust multi-band summary)
    fam_max = np.column_stack([np.max(z_top2[:, ix], axis=1) for ix in FAM_IDXS])   # (N, 4)
    fam_mean = np.column_stack([np.mean(z_top2[:, ix], axis=1) for ix in FAM_IDXS]) # (N, 4)
    # Harmonic comb strength (h1 + h2 + min(h1, h2)) per family
    comb_ir = 0.5 * (z_top2[:, IDX_BPFI1] + z_top2[:, IDX_BPFI2]) + np.minimum(z_top2[:, IDX_BPFI1], z_top2[:, IDX_BPFI2])
    comb_or = 0.5 * (z_top2[:, IDX_BPFO1] + z_top2[:, IDX_BPFO2]) + np.minimum(z_top2[:, IDX_BPFO1], z_top2[:, IDX_BPFO2])
    comb_ball = 0.5 * (z_top2[:, IDX_BSF1] + z_top2[:, IDX_BSF2]) + np.minimum(z_top2[:, IDX_BSF1], z_top2[:, IDX_BSF2])
    comb_cage = 0.5 * (z_top2[:, IDX_FTF1] + z_top2[:, IDX_FTF2]) + np.minimum(z_top2[:, IDX_FTF1], z_top2[:, IDX_FTF2])
    # Sideband contrast for IR vs OR
    sb_contrast = 0.5 * (z_top2[:, IDX_SB_M1] + z_top2[:, IDX_SB_P1]) - z_top2[:, IDX_BPFO1]
    bsf_2v1 = z_top2[:, IDX_BSF2] - z_top2[:, IDX_BSF1]

    # Relative excess share across 4 families
    pos_fam = np.maximum(fam_max, 0.0)
    fam_share = pos_fam / (pos_fam.sum(axis=1, keepdims=True) + 1e-4)

    feats = np.hstack([
        z_b0, z_max, z_mean, z_top2,
        fam_max, fam_mean,
        np.column_stack([comb_ir, comb_or, comb_ball, comb_cage, sb_contrast, bsf_2v1]),
        fam_share,
    ])
    return np.nan_to_num(feats, nan=0.0).astype(np.float32)


def build_aligned_bank() -> pd.DataFrame:
    """Compute per-window z-score features (SC and CG) for all geometry-known sets."""
    records = []
    for ds in GEOM_SETS:
        meta = pd.read_parquet(BANK_DIR / f"{ds}_meta.parquet")
        xg = np.load(BANK_DIR / f"{ds}.npz")["X_geom"]  # (N, 7, 17)
        active = [k for k in range(xg.shape[1]) if np.isfinite(xg[:, k, :]).any()]
        X = np.nan_to_num(xg[:, active, :], nan=0.0).astype(np.float64)
        df = prepare_meta(ds, meta)
        if ds == "paderborn":
            df["unit"] = "paderborn/rig"
        wp_ds = PARITY_MAP.get(ds, ds)

        for u, d in df.groupby("unit"):
            h = d[d.label == 0]
            f = d[(d.label >= 1) & (d.label <= 4)]
            if h.empty or f.empty:
                continue
            R = reference_condition(wp_ds, h)
            refR = cap(h[h.condition.isin(R) & (h.half == 1)])

            for regime in ("SC", "CG"):
                for c in sorted(set(d.condition)):
                    if regime == "CG" and c in R and len(set(h.condition)) > 1:
                        continue
                    ref = cap(h[(h.condition == c) & (h.half == 1)]) if regime == "SC" else refR
                    neg = cap(h[(h.condition == c) & (h.half == 2)])
                    pos = cap(f[f.condition == c])
                    if len(ref) < 9 or pos.empty:
                        continue
                    mu = np.mean(X[ref.index], axis=0)
                    sd = np.maximum(np.std(X[ref.index], axis=0), 1e-4)

                    for sub_df, is_h in ((neg, True), (pos, False)):
                        if sub_df.empty:
                            continue
                        z_mb = (X[sub_df.index] - mu[None, :, :]) / sd[None, :, :]
                        feats = extract_80_features(z_mb)
                        # Also store v1.1 and v1.2 physics scores
                        z0 = z_mb[:, 0, :]
                        v11_scores = np.column_stack([np.max(z0[:, ix], axis=1) for ix in FAM_IDXS])
                        z_top2 = feats[:, 51:68]  # 4th block of 17
                        v12_scores = np.column_stack([np.max(z_top2[:, ix], axis=1) for ix in FAM_IDXS])
                        records.append({
                            "dataset": ds,
                            "group": df["group"].iloc[0],
                            "unit": u,
                            "condition": c,
                            "regime": regime,
                            "is_healthy": is_h,
                            "labels": sub_df["label"].to_numpy(dtype=np.int64),
                            "feats": feats,
                            "v11_pred": np.argmax(v11_scores, axis=1) + 1,
                            "v12_pred": np.argmax(v12_scores, axis=1) + 1,
                        })
    return pd.DataFrame(records)


class GeomCosineMLP(nn.Module):
    def __init__(self, in_dim: int = 82, hid: int = 128, emb_dim: int = 64, num_classes: int = 4) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hid, hid),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hid, emb_dim),
        )
        self.prototypes = nn.Parameter(torch.randn(num_classes, emb_dim) * 0.02)
        self.scale = nn.Parameter(torch.tensor(12.0))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.enc(x), dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        p = F.normalize(self.prototypes, dim=-1)
        return self.scale.clamp(1.0, 32.0) * (z @ p.t()), z


def supcon_loss(z: torch.Tensor, y: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    B = z.size(0)
    if B < 2:
        return z.new_zeros(())
    sim = (z @ z.t()) / temp
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y.unsqueeze(0) == y.unsqueeze(1)) & (~eye)
    has = pos.any(dim=1)
    if not has.any():
        return z.new_zeros(())
    lp = F.log_softmax(sim, dim=1)
    return -(lp * pos.float()).sum(1)[has].div(pos.float().sum(1)[has]).mean()


def metrics_for(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "fault_bacc": float(balanced_accuracy_score(y_true, y_pred)),
        "rec_IR": float((y_pred[y_true == 1] == 1).mean()) if (y_true == 1).any() else np.nan,
        "rec_OR": float((y_pred[y_true == 2] == 2).mean()) if (y_true == 2).any() else np.nan,
        "rec_Ball": float((y_pred[y_true == 3] == 3).mean()) if (y_true == 3).any() else np.nan,
        "rec_Cage": float((y_pred[y_true == 4] == 4).mean()) if (y_true == 4).any() else np.nan,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bank = build_aligned_bank()
    groups = sorted(bank["group"].unique())
    print(f"Loaded {len(bank)} condition-blocks across {len(groups)} LOGO groups: {groups}", flush=True)

    rows = []
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in groups:
            tr_df = sub[(sub["group"] != grp) & (~sub["is_healthy"])]
            te_df = sub[(sub["group"] == grp) & (~sub["is_healthy"])]
            te_h_df = sub[(sub["group"] == grp) & (sub["is_healthy"])]
            if tr_df.empty or te_df.empty:
                continue

            X_tr = np.vstack(tr_df["feats"].to_list())
            y_tr = np.concatenate(tr_df["labels"].to_list()) - 1  # 0..3
            # Balance training sample weights uniformly across (source_group, class)
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr_df.iterrows()])

            X_te = np.vstack(te_df["feats"].to_list())
            y_te = np.concatenate(te_df["labels"].to_list())      # 1..4
            v11_te = np.concatenate(te_df["v11_pred"].to_list())
            v12_te = np.concatenate(te_df["v12_pred"].to_list())

            rows.append({"group": grp, "regime": regime, "method": "v1.1_physics", "seed": 0, **metrics_for(y_te, v11_te)})
            rows.append({"group": grp, "regime": regime, "method": "v1.2_mb_physics", "seed": 0, **metrics_for(y_te, v12_te)})

            # Balanced sample indices by (group, class)
            pair_pools = {}
            for c in range(4):
                for sg in np.unique(g_tr):
                    idx = np.where((y_tr == c) & (g_tr == sg))[0]
                    if len(idx):
                        pair_pools.setdefault(c, []).append(idx)

            # 3. Balanced L2 Logistic Regression
            rng = np.random.default_rng(0)
            bal_idx = []
            for c in range(4):
                pools = pair_pools.get(c, [])
                if not pools:
                    continue
                per_p = max(1, 500 // len(pools))
                for p_idx in pools:
                    bal_idx.append(rng.choice(p_idx, size=per_p, replace=len(p_idx) < per_p))
            bal_idx = np.concatenate(bal_idx)
            clf = LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced")
            clf.fit(X_tr[bal_idx], y_tr[bal_idx])
            yp_lr = clf.predict(X_te) + 1
            rows.append({"group": grp, "regime": regime, "method": "geom_logreg", "seed": 0, **metrics_for(y_te, yp_lr)})

            # Target healthy features for WP32c transplantation
            X_te_h = np.vstack(te_h_df["feats"].to_list()) if len(te_h_df) else np.zeros((16, X_tr.shape[1]), dtype=np.float32)

            # 4 & 5. GeomCosineMLP + WP32c Transplant Prototypes (5 seeds)
            for seed in range(5):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                model = GeomCosineMLP(in_dim=X_tr.shape[1], hid=128, emb_dim=64, num_classes=4)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

                model.train()
                for step in range(400):
                    # Sample 64 balanced across classes & source groups
                    b_idx = []
                    for c in range(4):
                        pools = pair_pools.get(c, [])
                        if not pools:
                            continue
                        for _ in range(16):
                            p = pools[srng.integers(len(pools))]
                            b_idx.append(p[srng.integers(len(p))])
                    b_idx = np.array(b_idx)
                    xb = torch.from_numpy(X_tr[b_idx])
                    # Mild feature-scale / noise augmentation
                    xb = xb * (0.8 + 0.4 * torch.rand(xb.size(0), 1)) + torch.randn_like(xb) * 0.1
                    yb = torch.from_numpy(y_tr[b_idx])
                    opt.zero_grad()
                    logits, z = model(xb)
                    loss = F.cross_entropy(logits, yb, label_smoothing=0.05) + 0.3 * supcon_loss(z, yb, 0.1)
                    loss.backward()
                    opt.step()

                model.eval()
                with torch.no_grad():
                    logits_te, z_te = model(torch.from_numpy(X_te))
                    yp_mlp = logits_te.argmax(1).numpy() + 1
                    rows.append({"group": grp, "regime": regime, "method": "geom_cos_mlp", "seed": seed, **metrics_for(y_te, yp_mlp)})

                    # WP32c: Transplant source class residuals onto target healthy X_te_h
                    protos = []
                    for c in range(4):
                        pools = pair_pools.get(c, [])
                        if not pools:
                            protos.append(torch.zeros(64))
                            continue
                        c_idx = np.concatenate(pools)
                        sel_src = c_idx[srng.integers(len(c_idx), size=128)]
                        sel_h = srng.integers(len(X_te_h), size=128)
                        scale = srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                        x_trans = X_te_h[sel_h] + np.maximum(X_tr[sel_src], 0.0) * scale
                        z_tr_c = model.encode(torch.from_numpy(x_trans))
                        protos.append(F.normalize(z_tr_c.mean(dim=0), dim=0))
                    P_target = torch.stack(protos, dim=0)  # (4, 64)
                    yp_wp32c = (z_te @ P_target.t()).argmax(1).numpy() + 1
                    rows.append({"group": grp, "regime": regime, "method": "wp32c_transplant", "seed": seed, **metrics_for(y_te, yp_wp32c)})

    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "logo_rows.csv", index=False, float_format="%.4f")

    # Average over seeds per (regime, method, group), then across groups
    gmean = rdf.groupby(["regime", "method", "group"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().reset_index()
    summ = gmean.groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4)
    print("\n=== WP32 Geometry-Aligned Zero-Shot Fault Typing (6 LOGO Groups) ===")
    print(summ.to_string())
    summ.to_csv(OUT_DIR / "summary.csv")

    print("\n=== Per-Group CG fault_bacc ===")
    piv = gmean[gmean["regime"] == "CG"].pivot(index="group", columns="method", values="fault_bacc").round(4)
    print(piv.to_string())


if __name__ == "__main__":
    main()
