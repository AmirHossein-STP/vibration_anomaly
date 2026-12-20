"""Step 4: Pretrain Vib-MAE on all 18 dev datasets (including unlabeled RTF) and fine-tune LOGO.

Usage:
    python scripts/analysis/p5_path2_mae.py --pretrain-epochs 20 --ft-epochs 30 --seeds 0
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))

from domain_adaptation.data.p5_episodic import (  # noqa: E402
    EVAL_GROUPS,
    STFT_DIR,
    BankStore,
    EpisodicTrainDataset,
    apply_coherent_episode_aug,
)
from domain_adaptation.models.p5_models import InContextCrossAttnTransformer  # noqa: E402
from domain_adaptation.models.p5_vibmae import VibMAE, load_mae_into_transformer  # noqa: E402
from p5_path2_train import LABELED_SETS, evaluate_fold, supcon_loss  # noqa: E402

ALL_18_DEV = [d for d in (LABELED_SETS + ["paderborn_ldm", "xjtu_sy", "unsw"]) if (STFT_DIR / f"{d}.npz").is_file()]
OUT_DIR = Path("outputs/p5/path2/vibmae")


def pretrain_mae(X_all: torch.Tensor, epochs: int, batch_size: int, lr: float, device: torch.device) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = OUT_DIR / "vibmae_pretrained.pt"
    if ckpt_path.is_file():
        print(f"[VibMAE] Using existing checkpoint {ckpt_path}", flush=True)
        return ckpt_path

    N = len(X_all)
    mae = VibMAE(dim=256, depth=4, num_heads=8).to(device)
    opt = torch.optim.AdamW(mae.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    steps_per_ep = max(1, min(N, 120000) // batch_size)

    print(f"[VibMAE] Pretraining on {N} windows for {epochs} epochs ({steps_per_ep} steps/ep)...", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(0)
    for ep in range(epochs):
        mae.train()
        tot_loss = 0.0
        for _ in range(steps_per_ep):
            idx = rng.integers(0, N, size=batch_size)
            x = X_all[idx].float().to(device)
            # Random EQ curve augmentation
            freqs = torch.linspace(0, np.pi, x.size(2), device=device).view(1, 1, -1)
            coeffs = torch.randn(batch_size, 5, 1, device=device) * (1.2 / np.sqrt(5))
            ks = torch.arange(1, 6, device=device, dtype=torch.float32).view(1, 5, 1)
            h_rand = (coeffs * torch.cos(ks * freqs)).sum(dim=1).view(batch_size, 1, -1, 1)
            x = x + h_rand + torch.randn_like(x) * 0.12

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = mae(x, mask_ratio=0.75)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mae.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
        sched.step()
        if (ep + 1) in (1, 5, 10, epochs):
            print(f"  [MAE ep {ep+1:2d}/{epochs}] mse={tot_loss/steps_per_ep:.4f} ({time.time()-t0:.0f}s)", flush=True)

    torch.save(mae.state_dict(), ckpt_path)
    print(f"[VibMAE] Saved {ckpt_path} in {time.time() - t0:.1f}s", flush=True)
    return ckpt_path


def finetune_logo(
    store: BankStore,
    X_dev: torch.Tensor,
    mae_state: dict,
    held_out_group: str,
    seed: int,
    epochs: int,
    episodes: int,
    batch_size: int,
    lr: float,
    K: int,
    device: torch.device,
) -> list[dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = EpisodicTrainDataset(store, held_out_group=held_out_group, K=K, cg_prob=0.7,
                              episodes_per_epoch=episodes, seed=seed)
    model = InContextCrossAttnTransformer(dim=256, depth=4, num_heads=8, num_classes=5, num_rigs=len(store.groups)).to(device)
    load_mae_into_transformer(mae_state, model)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    steps = max(1, episodes // batch_size)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        grl_lam = min(0.3, 0.3 * (ep + 1) / max(1, epochs // 2))
        ep_loss, ep_corr, ep_n = 0.0, 0, 0
        for _ in range(steps):
            q_idx, s_idx, m, gm, lbl, rid = ds.sample_batch(batch_size)
            q = X_dev[q_idx].float()
            s = X_dev[s_idx].float()
            m, gm, lbl, rid = m.to(device), gm.to(device), lbl.to(device), rid.to(device)
            q, s, m, gm = apply_coherent_episode_aug(q, s, m, gm, geom_dropout=0.30, eq_std=1.2, awgn_std=0.12)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(q, s, m, gm, grl_lambda=grl_lam)
                loss = F.cross_entropy(out["logits"], lbl, label_smoothing=0.05)
                loss = loss + 0.2 * F.cross_entropy(out["rig_logits"], rid)
                loss = loss + 0.3 * supcon_loss(out["emb"].float(), lbl, temp=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item()) * len(lbl)
            ep_corr += int((out["logits"].argmax(1) == lbl).sum().item())
            ep_n += len(lbl)
        sched.step()
        if (ep + 1) in (1, epochs // 2, epochs):
            print(f"    ep {ep+1:2d}/{epochs}: loss={ep_loss/ep_n:.3f} train_acc={ep_corr/ep_n:.3f}", flush=True)

    dt = time.time() - t0
    (OUT_DIR / "ckpt").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUT_DIR / "ckpt" / f"{held_out_group}_s{seed}.pt")

    rows = []
    for regime in ("SC", "CG"):
        res = evaluate_fold(model, store, X_dev, held_out_group, regime, device, K=K)
        if res:
            rows.append({**res, "arch": "vibmae", "seed": seed, "train_s": round(dt, 1)})
        res_ng = evaluate_fold(model, store, X_dev, held_out_group, regime, device, K=K, eval_nogeom=True)
        if res_ng:
            rows.append({**res_ng, "arch": "vibmae_nogeom", "seed": seed, "train_s": round(dt, 1)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-epochs", type=int, default=20)
    ap.add_argument("--ft-epochs", type=int, default=30)
    ap.add_argument("--episodes", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Stage 1: Load all 18 dev datasets in CPU RAM (~7.5 GB) for Vib-MAE pretraining
    store_all = BankStore.load(datasets=ALL_18_DEV)
    ckpt = pretrain_mae(store_all.X, a.pretrain_epochs, 256, 3e-4, device)
    mae_state = torch.load(ckpt, map_location="cpu")
    del store_all

    # Stage 2: Load labeled sets onto GPU (~3 GB) for episodic LOGO fine-tuning
    store = BankStore.load(datasets=LABELED_SETS)
    X_dev = store.X.to(device)
    all_rows = []
    for seed in a.seeds:
        for grp in EVAL_GROUPS:
            rows = finetune_logo(store, X_dev, mae_state, grp, seed, a.ft_epochs, a.episodes, a.batch_size, a.lr, a.K, device)
            all_rows.extend(rows)
            sc = next((r for r in rows if r["regime"] == "SC" and r["arch"] == "vibmae"), {})
            cg = next((r for r in rows if r["regime"] == "CG" and r["arch"] == "vibmae"), {})
            print(f"  [s{seed} {grp:16s}] SC bacc={sc.get('fault_bacc', np.nan):.3f} auc={sc.get('auc', np.nan):.3f} | "
                  f"CG bacc={cg.get('fault_bacc', np.nan):.3f} auc={cg.get('auc', np.nan):.3f} ({sc.get('train_s', 0):.0f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "logo_rows.csv", index=False, float_format="%.5g")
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
    print("\n=== [VibMAE Fine-Tuned] LOGO Summary ===")
    print(summ.to_string())
    summ.to_csv(OUT_DIR / "summary.csv")


if __name__ == "__main__":
    main()
