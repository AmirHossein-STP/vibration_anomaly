"""WP32 + WP35: Evaluate Geometry-Aligned + Transplant Zero-Shot Fault Typer on IMS (Rexnord ZA-2115).

Trains 5-seed GeomCosineMLP + WP32c on all 6 geometry-known dev groups,
then scores ONCE on IMS (T1_B3 IR, T1_B4 Ball, T2_B1 OR, T3_B3 OR) vs v1.1_physics.

Usage:
    python scripts/analysis/p5_geom_ims_exam.py
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "remote/datasets")

from domain_adaptation.bearings import lookup  # noqa: E402
from domain_adaptation.features.cot import time_envelope  # noqa: E402
from domain_adaptation.features.geofree import _spectrum  # noqa: E402
from domain_adaptation.features.physics_v2 import read_families  # noqa: E402
from p5_geom_typing import FAM_IDXS, GeomCosineMLP, build_aligned_bank, extract_80_features, supcon_loss  # noqa: E402
from p5_geom_typing_v2 import add_direction_features  # noqa: E402
from safe_extract import extract_rar  # noqa: E402

CLASS_NAMES = {1: "IR", 2: "OR", 3: "Ball", 4: "Cage"}


def extract_ims_geom(files: list[Path], col: int, geom) -> np.ndarray:
    """Extract (N_win, 4, 17) X_geom for IMS (20 kHz -> 4 bands)."""
    bands = [None, (500, 2000), (2000, 4000), (4000, 6500)]
    rows = []
    for fp in files:
        x = np.loadtxt(fp)[:, col].astype(np.float64)
        fs = 20000.0
        win = 20000
        # 1 window per file (first 1s) for fast clean evaluation across 25 files
        w = x[:win]
        xg = np.zeros((len(bands), 17), dtype=np.float64)
        for k, b in enumerate(bands):
            env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
            f, sp = _spectrum(env, 1.0 / fs)
            xg[k] = np.fromiter(read_families(f / (2000.0 / 60.0), sp, geom).values(), dtype=np.float64, count=17)
        rows.append(xg)
    return np.stack(rows, axis=0)


def main() -> None:
    # 1. Train 5-seed ensemble on ALL 6 geometry-known dev groups
    bank = build_aligned_bank()
    tr_df = bank[(bank["regime"] == "SC") & (~bank["is_healthy"])]
    X_tr = add_direction_features(np.vstack(tr_df["feats"].to_list()))
    y_tr = np.concatenate(tr_df["labels"].to_list()) - 1
    g_tr = np.concatenate([np.full(len(r["labels"]), r["group"]) for _, r in tr_df.iterrows()])

    pair_pools = {}
    for c in range(4):
        for sg in np.unique(g_tr):
            idx = np.where((y_tr == c) & (g_tr == sg))[0]
            if len(idx):
                pair_pools.setdefault(c, []).append(idx)

    models = []
    for seed in range(5):
        torch.manual_seed(seed)
        srng = np.random.default_rng(seed)
        m = GeomCosineMLP(in_dim=X_tr.shape[1], hid=128, emb_dim=64, num_classes=4)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        m.train()
        for _ in range(500):
            b_idx = []
            for c in range(4):
                pools = pair_pools[c]
                for _ in range(16):
                    p = pools[srng.integers(len(pools))]
                    b_idx.append(p[srng.integers(len(p))])
            b_idx = np.array(b_idx)
            xb = torch.from_numpy(X_tr[b_idx])
            xb = xb * (0.8 + 0.4 * torch.rand(xb.size(0), 1)) + torch.randn_like(xb) * 0.1
            yb = torch.from_numpy(y_tr[b_idx])
            opt.zero_grad()
            logits, z = m(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.05) + 0.3 * supcon_loss(z, yb, 0.1)
            loss.backward()
            opt.step()
        m.eval()
        models.append(m)

    # 2. Unpack IMS if needed & score
    ims_scratch = Path("/home/homa/work/scratch/ims_exam")
    if not (ims_scratch / "unpacked").is_dir():
        ims_scratch.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile("/mnt/vault/datasets/ims/nasa-legacy-ims-zip/raw/IMS.zip") as z:
            z.extractall(ims_scratch / "raw")
        for rar in sorted((ims_scratch / "raw").rglob("*.rar")):
            if "__MACOSX" in rar.parts or rar.name.startswith("._"):
                continue
            extract_rar(rar, ims_scratch / "unpacked" / rar.stem)

    stamp = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")
    tmap = {"2003.10": 1, "2004.02": 2, "2004.03": 3}
    tdirs = {}
    for d in {p.parent for p in (ims_scratch / "unpacked").rglob("*") if p.is_file() and stamp.match(p.name) and "__MACOSX" not in p.parts}:
        first = sorted(p.name for p in d.iterdir() if stamp.match(p.name))[0]
        tdirs[tmap[first[:7]]] = d

    geom_ims = lookup("Rexnord ZA-2115")
    ims_cases = [(1, 2, "T1_B3", "IR"), (1, 3, "T1_B4", "Ball"), (2, 0, "T2_B1", "OR"), (3, 2, "T3_B3", "OR")]

    out_rows = []
    for tnum, col, uname, tfault in ims_cases:
        files = sorted(p for p in tdirs[tnum].iterdir() if stamp.match(p.name))
        n_tot = len(files)
        f_ref = [files[i] for i in np.linspace(0, min(149, n_tot - 1), 30, dtype=int)]
        f_neg = [files[i] for i in np.linspace(150, min(299, n_tot - 1), 30, dtype=int)]
        f_pos = [files[i] for i in np.linspace(int(0.85 * n_tot), n_tot - 1, 30, dtype=int)]

        xr = extract_ims_geom(f_ref, col, geom_ims)
        xn = extract_ims_geom(f_neg, col, geom_ims)
        xp = extract_ims_geom(f_pos, col, geom_ims)

        mu = np.mean(xr, axis=0)
        sd = np.maximum(np.std(xr, axis=0), 1e-4)
        zn = (xn - mu[None]) / sd[None]
        zp = (xp - mu[None]) / sd[None]

        feat_n = add_direction_features(extract_80_features(zn))
        feat_p = add_direction_features(extract_80_features(zp))

        # v1.1 physics typing
        v11_scores = np.column_stack([np.max(zp[:, 0, ix], axis=1) for ix in FAM_IDXS])
        v11_pred = np.argmax(v11_scores, axis=1) + 1
        v11_maj = CLASS_NAMES[int(np.bincount(v11_pred, minlength=5).argmax())]

        # 5-seed GeomCosineMLP + WP32c
        p_mlp_l, p_tr_l = [], []
        base_dim = X_tr.shape[1] - 34
        srng = np.random.default_rng(0)
        with torch.no_grad():
            for m in models:
                lg, z_te = m(torch.from_numpy(feat_p))
                p_mlp_l.append(F.softmax(lg, dim=-1).numpy())
                protos = []
                for c in range(4):
                    c_idx = np.concatenate(pair_pools[c])
                    sel_src = c_idx[srng.integers(len(c_idx), size=128)]
                    sel_h = srng.integers(len(feat_n), size=128)
                    scale = srng.uniform(0.5, 1.5, size=(128, 1)).astype(np.float32)
                    x_trans = feat_n[sel_h, :base_dim] + np.maximum(X_tr[sel_src, :base_dim], 0.0) * scale
                    x_trans = add_direction_features(x_trans)
                    protos.append(F.normalize(m.encode(torch.from_numpy(x_trans)).mean(0), dim=0))
                P = torch.stack(protos, dim=0)
                p_tr_l.append(F.softmax(12.0 * (z_te @ P.t()), dim=-1).numpy())

        p_ens = 0.5 * np.mean(p_mlp_l, axis=0) + 0.5 * np.mean(p_tr_l, axis=0)
        ens_pred = np.argmax(p_ens, axis=1) + 1
        ens_maj = CLASS_NAMES[int(np.bincount(ens_pred, minlength=5).argmax())]
        acc_v11 = float((v11_pred == {"IR": 1, "OR": 2, "Ball": 3}[tfault]).mean())
        acc_ens = float((ens_pred == {"IR": 1, "OR": 2, "Ball": 3}[tfault]).mean())

        out_rows.append({
            "unit": uname, "true": tfault,
            "v1.1_pred": v11_maj, "v1.1_win_acc": round(acc_v11, 3),
            "geom_ens_pred": ens_maj, "geom_ens_win_acc": round(acc_ens, 3),
            "class_probs": np.round(p_ens.mean(0), 3).tolist(),
        })

    df = pd.DataFrame(out_rows)
    df.to_csv("outputs/p5/wp32_geom_typing/ims_exam_typing.csv", index=False)
    print("\n=== WP32 Geometry-Aligned Zero-Shot Typing on Sealed IMS (Rexnord ZA-2115) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
