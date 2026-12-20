"""Path 2 Unified LOGO Trainer & Evaluator (Steps 1-3).

Supports:
  --arch naive        Step 1: NaiveConvNeXt (query-only, no healthy support)
  --arch convnext     Step 2: RefConditionedConvNeXt (latent subtraction + FiLM + GRL)
  --arch transformer  Step 3: InContextCrossAttnTransformer (cross-attn + SupCon + Cosine)

Usage:
    python scripts/analysis/p5_path2_train.py --arch naive --seeds 0 1 2
    python scripts/analysis/p5_path2_train.py --arch convnext --seeds 0 1 2 3 4
    python scripts/analysis/p5_path2_train.py --arch transformer --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
from domain_adaptation.data.p5_episodic import (  # noqa: E402
    EVAL_GROUPS,
    BankStore,
    EpisodicTrainDataset,
    apply_coherent_episode_aug,
    build_eval_episodes,
)
from domain_adaptation.method import conformal_threshold  # noqa: E402
from domain_adaptation.models.p5_models import (  # noqa: E402
    InContextCrossAttnTransformer,
    NaiveConvNeXt,
    RefConditionedConvNeXt,
)

LABELED_SETS = [
    "cwru", "paderborn", "sqv_hr", "mafaulda_hr", "mfpt",
    "dirg_hr_full", "saarland_hr_full", "sdust_hr_full", "jnu_hr",
    "nln_emp", "upm_a_hr", "upm_b_hr", "upm_c_hr", "arkansas", "seu",
]
OUT_ROOT = Path("outputs/p5/path2")
CLASS_NAMES = {0: "Healthy", 1: "IR", 2: "OR", 3: "Ball", 4: "Cage"}


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    """Supervised Contrastive Loss on L2-normalized embeddings z (B, D)."""
    B = z.size(0)
    if B < 2:
        return z.new_zeros(())
    sim = (z @ z.t()) / temp
    # Mask self-similarity
    self_mask = torch.eye(B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(self_mask, -1e9)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~self_mask)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return z.new_zeros(())
    log_prob = F.log_softmax(sim, dim=1)
    pos_log_prob = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.float().sum(dim=1).clamp(min=1.0)
    return -pos_log_prob[has_pos].mean()


def make_model(arch: str, num_rigs: int) -> nn.Module:
    if arch == "naive":
        return NaiveConvNeXt(num_classes=5)
    if arch == "convnext":
        return RefConditionedConvNeXt(num_classes=5, num_rigs=num_rigs)
    if arch == "transformer":
        return InContextCrossAttnTransformer(dim=256, depth=4, num_heads=8, num_classes=5, num_rigs=num_rigs)
    raise ValueError(f"Unknown arch: {arch}")


@torch.no_grad()
def evaluate_fold(
    model: nn.Module,
    store: BankStore,
    X_dev: torch.Tensor,
    held_out_group: str,
    regime: str,
    device: torch.device,
    K: int = 8,
    eval_nogeom: bool = False,
    no_support: bool = False,
) -> dict | None:
    ev = build_eval_episodes(store, held_out_group, regime=regime, K=K, max_per_cond=200, seed=0)
    if ev is None:
        return None
    model.eval()
    N = len(ev["q_idx"])
    probs_all = []
    bs = 64
    for i in range(0, N, bs):
        q = X_dev[ev["q_idx"][i : i + bs]].float()
        s = X_dev[ev["s_idx"][i : i + bs]].float()
        if no_support:
            s = torch.zeros_like(s)
        m = ev["meta_vec"][i : i + bs].to(device)
        gm = ev["gmask"][i : i + bs].to(device)
        if eval_nogeom:
            m = m.clone()
            m[:, 2:] = 0.0
            gm = torch.zeros_like(gm)
        out = model(q, s, m, gm, grl_lambda=0.0)
        probs_all.append(F.softmax(out["logits"], dim=-1).cpu().numpy())

    probs = np.concatenate(probs_all, axis=0)
    y_true = ev["label"]
    y_pred = np.argmax(probs, axis=1)
    y_pred_4way = np.argmax(probs[:, 1:], axis=1) + 1
    anom = 1.0 - probs[:, 0]

    # Fault typing (4-way on faulty windows 1..4, plus 5-way)
    f_mask = y_true > 0
    fault_bacc = float(balanced_accuracy_score(y_true[f_mask], y_pred_4way[f_mask])) if f_mask.any() else np.nan
    fault_bacc_5way = float(balanced_accuracy_score(y_true[f_mask], y_pred[f_mask])) if f_mask.any() else np.nan
    all_bacc = float(balanced_accuracy_score(y_true, y_pred))

    # Per-class recall (4-way typing recall on faulty classes, Healthy recall on 0)
    recalls = {}
    for c, cname in CLASS_NAMES.items():
        cm = y_true == c
        pred_arr = y_pred if c == 0 else y_pred_4way
        recalls[f"rec_{cname}"] = float((pred_arr[cm] == c).mean()) if cm.any() else np.nan

    # Detection AUC and worst-unit FA (conformal threshold on healthy windows)
    h_mask = y_true == 0
    if h_mask.any() and f_mask.any():
        auc = float(roc_auc_score((y_true > 0).astype(int), anom))
        h_scores = anom[h_mask]
        thr = conformal_threshold(h_scores, 0.10) if len(h_scores) >= 9 else float(np.quantile(h_scores, 0.90))
        fa_units = []
        for u in np.unique(ev["unit"][h_mask]):
            um = h_mask & (ev["unit"] == u)
            fa_units.append(float((anom[um] > thr).mean()))
        worst_fa = float(np.max(fa_units)) if fa_units else np.nan
    else:
        auc, worst_fa = np.nan, np.nan

    return {
        "group": held_out_group,
        "regime": regime,
        "n_eval": N,
        "fault_bacc": fault_bacc,
        "fault_bacc_5way": fault_bacc_5way,
        "all_bacc": all_bacc,
        "auc": auc,
        "worst_fa": worst_fa,
        **recalls,
    }


def train_one_fold(
    store: BankStore,
    X_dev: torch.Tensor,
    held_out_group: str,
    arch: str,
    seed: int,
    epochs: int,
    episodes_per_epoch: int,
    batch_size: int,
    lr: float,
    K: int,
    device: torch.device,
    no_support: bool = False,
    no_eq: bool = False,
    no_grl: bool = False,
    max_groups: int | None = None,
    save_dir: Path | None = None,
) -> list[dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    ds = EpisodicTrainDataset(store, held_out_group=held_out_group, K=K, cg_prob=0.7,
                              episodes_per_epoch=episodes_per_epoch, seed=seed)
    if max_groups is not None and max_groups < len(ds.train_groups):
        rng = np.random.default_rng(seed)
        keep_g = sorted(rng.choice(ds.train_groups, size=max_groups, replace=False).tolist())
        ds.train_groups = keep_g

    model = make_model(arch, len(store.groups)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    use_bf16 = device.type == "cuda"

    steps_per_epoch = max(1, episodes_per_epoch // batch_size)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        grl_lam = 0.0 if (no_grl or arch == "naive") else min(0.3, 0.3 * (ep + 1) / max(1, epochs // 2))
        ep_loss, ep_correct, ep_n = 0.0, 0, 0
        for _ in range(steps_per_epoch):
            q_idx, s_idx, m, gm, lbl, rid = ds.sample_batch(batch_size)
            q = X_dev[q_idx].float()
            s = X_dev[s_idx].float()
            m = m.to(device, non_blocking=True)
            gm = gm.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            rid = rid.to(device, non_blocking=True)

            q, s, m, gm = apply_coherent_episode_aug(
                q, s, m, gm,
                geom_dropout=0.30,
                eq_std=0.0 if no_eq else 1.2,
                awgn_std=0.0 if no_eq else 0.12,
            )
            if no_support:
                s = torch.zeros_like(s)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(q, s, m, gm, grl_lambda=grl_lam)
                loss = F.cross_entropy(out["logits"], lbl, label_smoothing=0.05)
                if out.get("rig_logits") is not None:
                    loss = loss + 0.2 * F.cross_entropy(out["rig_logits"], rid)
                if arch in ("convnext", "transformer") and "emb" in out:
                    loss = loss + 0.3 * supcon_loss(out["emb"].float(), lbl, temp=0.1)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item()) * len(lbl)
            ep_correct += int((out["logits"].argmax(1) == lbl).sum().item())
            ep_n += len(lbl)
        sched.step()
        if (ep + 1) in (1, epochs // 2, epochs):
            print(f"    ep {ep+1:2d}/{epochs}: loss={ep_loss/ep_n:.3f} train_acc={ep_correct/ep_n:.3f}", flush=True)

    dt = time.time() - t0
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / f"{held_out_group}_s{seed}.pt")

    rows = []
    for regime in ("SC", "CG"):
        res = evaluate_fold(model, store, X_dev, held_out_group, regime, device, K=K, no_support=no_support)
        if res:
            rows.append({**res, "arch": arch, "seed": seed, "train_s": round(dt, 1)})
        if arch != "naive":
            res_ng = evaluate_fold(model, store, X_dev, held_out_group, regime, device, K=K, eval_nogeom=True, no_support=no_support)
            if res_ng:
                rows.append({**res_ng, "arch": f"{arch}_nogeom", "seed": seed, "train_s": round(dt, 1)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["naive", "convnext", "transformer"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--no-support", action="store_true")
    ap.add_argument("--no-eq", action="store_true")
    ap.add_argument("--no-grl", action="store_true")
    ap.add_argument("--max-groups", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--save-ckpt", action="store_true")
    a = ap.parse_args()

    tag = a.tag or a.arch
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    store = BankStore.load(datasets=LABELED_SETS)
    X_dev = store.X.to(device)
    print(f"[{tag}] Loaded {len(store.meta)} windows onto {device} ({X_dev.numel() * 2 / 1e9:.2f} GB), seeds={a.seeds}, epochs={a.epochs}", flush=True)

    all_rows = []
    for seed in a.seeds:
        for grp in EVAL_GROUPS:
            rows = train_one_fold(
                store, X_dev, grp, a.arch, seed, a.epochs, a.episodes, a.batch_size, a.lr, a.K, device,
                no_support=a.no_support, no_eq=a.no_eq, no_grl=a.no_grl, max_groups=a.max_groups,
                save_dir=(out_dir / "ckpt") if a.save_ckpt else None,
            )
            all_rows.extend(rows)
            sc = next((r for r in rows if r["regime"] == "SC" and r["arch"] == a.arch), {})
            cg = next((r for r in rows if r["regime"] == "CG" and r["arch"] == a.arch), {})
            print(f"  [s{seed} {grp:16s}] SC bacc={sc.get('fault_bacc', np.nan):.3f} auc={sc.get('auc', np.nan):.3f} | "
                  f"CG bacc={cg.get('fault_bacc', np.nan):.3f} auc={cg.get('auc', np.nan):.3f} ({sc.get('train_s', 0):.0f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "logo_rows.csv", index=False, float_format="%.5g")

    # Summary across groups & seeds
    summ = df.groupby(["arch", "regime"]).agg(
        fault_bacc=("fault_bacc", "mean"),
        all_bacc=("all_bacc", "mean"),
        auc=("auc", "mean"),
        worst_fa=("worst_fa", "mean"),
        rec_IR=("rec_IR", "mean"),
        rec_OR=("rec_OR", "mean"),
        rec_Ball=("rec_Ball", "mean"),
        rec_Cage=("rec_Cage", "mean"),
    ).round(4)
    print(f"\n=== [{tag}] LOGO Summary ===")
    print(summ.to_string())
    summ.to_csv(out_dir / "summary.csv")


if __name__ == "__main__":
    main()
