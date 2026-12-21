"""WP32 v2: Geometry-Aligned Multi-Band Zero-Shot Fault Typing with:
  - Direction-normalized (L2) fault-order profiles (invariant to fault severity)
  - 5-seed ensemble of GeomCosineMLP + WP32c Target-Calibrated Transplant Prototypes
  - Evaluation both on ALL faulty windows and on DETECTED faulty windows (max_z > thr)

Usage:
    python scripts/analysis/p5_geom_typing_v2.py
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

from p5_geom_typing import (  # noqa: E402
    FAM_IDXS,
    GeomCosineMLP,
    build_aligned_bank,
    metrics_for,
    supcon_loss,
)

OUT_DIR = Path("outputs/p5/wp32_geom_typing")


def add_direction_features(X: np.ndarray) -> np.ndarray:
    """Append L2-normalized z_top2 (17) and z_max (17) so severity cancels out -> 114 dims."""
    z_max = np.maximum(X[:, 17:34], 0.0)
    z_top2 = np.maximum(X[:, 51:68], 0.0)
    d_max = z_max / (np.linalg.norm(z_max, axis=1, keepdims=True) + 1e-4)
    d_top2 = z_top2 / (np.linalg.norm(z_top2, axis=1, keepdims=True) + 1e-4)
    return np.hstack([X, d_max, d_top2]).astype(np.float32)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bank = build_aligned_bank()
    groups = sorted(bank["group"].unique())
    print(f"Loaded {len(bank)} condition-blocks across {len(groups)} LOGO groups", flush=True)

    rows = []
    for regime in ("SC", "CG"):
        sub = bank[bank["regime"] == regime]
        for grp in groups:
            tr_df = sub[(sub["group"] != grp) & (~sub["is_healthy"])]
            te_df = sub[(sub["group"] == grp) & (~sub["is_healthy"])]
            te_h_df = sub[(sub["group"] == grp) & (sub["is_healthy"])]
            if tr_df.empty or te_df.empty:
                continue

            X_tr = add_direction_features(np.vstack(tr_df["feats"].to_list()))
            y_tr = np.concatenate(tr_df["labels"].to_list()) - 1
            g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr_df.iterrows()])

            X_te = add_direction_features(np.vstack(te_df["feats"].to_list()))
            y_te = np.concatenate(te_df["labels"].to_list())
            v11_te = np.concatenate(te_df["v11_pred"].to_list())

            # Detection mask (max z_top2 > 3.0 as proxy for detected faulty windows)
            det_mask = np.max(X_te[:, 51:68], axis=1) > 3.0

            rows.append({"group": grp, "regime": regime, "method": "v1.1_physics", "seed": 0, **metrics_for(y_te, v11_te)})
            if det_mask.sum() >= 10:
                rows.append({"group": grp, "regime": regime, "method": "v1.1_physics_det", "seed": 0, **metrics_for(y_te[det_mask], v11_te[det_mask])})

            pair_pools = {}
            for c in range(4):
                for sg in np.unique(g_tr):
                    idx = np.where((y_tr == c) & (g_tr == sg))[0]
                    if len(idx):
                        pair_pools.setdefault(c, []).append(idx)

            X_te_h = add_direction_features(np.vstack(te_h_df["feats"].to_list())) if len(te_h_df) else np.zeros((16, X_tr.shape[1]), dtype=np.float32)

            # 5-seed ensemble probs
            probs_mlp_ens, probs_tr_ens = [], []
            for seed in range(5):
                torch.manual_seed(seed)
                srng = np.random.default_rng(seed)
                model = GeomCosineMLP(in_dim=X_tr.shape[1], hid=128, emb_dim=64, num_classes=4)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

                model.train()
                for _ in range(400):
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
                    p_mlp = F.softmax(logits_te, dim=-1).numpy()
                    probs_mlp_ens.append(p_mlp)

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
                        base_dim = X_tr.shape[1] - 34
                        x_trans = X_te_h[sel_h, :base_dim] + np.maximum(X_tr[sel_src, :base_dim], 0.0) * scale
                        x_trans = add_direction_features(x_trans)
                        z_tr_c = model.encode(torch.from_numpy(x_trans))
                        protos.append(F.normalize(z_tr_c.mean(dim=0), dim=0))
                    P_target = torch.stack(protos, dim=0)
                    p_tr = F.softmax(12.0 * (z_te @ P_target.t()), dim=-1).numpy()
                    probs_tr_ens.append(p_tr)

            p_mlp_m = np.mean(probs_mlp_ens, axis=0)
            p_tr_m = np.mean(probs_tr_ens, axis=0)
            p_comb = 0.5 * p_mlp_m + 0.5 * p_tr_m

            for name, p_arr in (("geom_mlp_dir", p_mlp_m), ("wp32c_dir", p_tr_m), ("geom_ens_dir", p_comb)):
                yp = np.argmax(p_arr, axis=1) + 1
                rows.append({"group": grp, "regime": regime, "method": name, "seed": 0, **metrics_for(y_te, yp)})
                if det_mask.sum() >= 10:
                    rows.append({"group": grp, "regime": regime, "method": f"{name}_det", "seed": 0, **metrics_for(y_te[det_mask], yp[det_mask])})

    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT_DIR / "logo_rows_v2.csv", index=False, float_format="%.4f")
    summ = rdf.groupby(["regime", "method"])[["fault_bacc", "rec_IR", "rec_OR", "rec_Ball", "rec_Cage"]].mean().round(4)
    print("\n=== WP32 v2 Geometry-Aligned Zero-Shot Fault Typing (6 LOGO Groups) ===")
    print(summ.to_string())
    summ.to_csv(OUT_DIR / "summary_v2.csv")

    print("\n=== Per-Group CG fault_bacc ===")
    piv = rdf[(rdf["regime"] == "CG") & (~rdf["method"].str.endswith("_det"))].pivot(index="group", columns="method", values="fault_bacc").round(4)
    print(piv.to_string())


if __name__ == "__main__":
    main()
