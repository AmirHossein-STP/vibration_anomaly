"""Step 5 (WP35): Freeze Best Path 2 Models & Run Sealed Final Exam (wind_turbine, ims).

Freezes RefConditionedConvNeXt (detection winner) and InContextCrossAttnTransformer
(typing winner) trained on ALL 12 dev groups (3 seeds), then scores ONCE on:
  - wind_turbine (50 days, 97.656 kHz, inner race fault)
  - ims (Tests 1-3, 20 kHz, 2000 rpm, Rexnord ZA-2115: T1B3 IR, T1B4 Ball, T2B1 OR, T3B3 OR)
Compared side-by-side against Path 1 (v1.2 multi-band topk5).

Usage:
    python scripts/analysis/p5_sealed_exam.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "remote/datasets")

from domain_adaptation.bearings import lookup  # noqa: E402
from domain_adaptation.data.p5_episodic import BankStore, EpisodicTrainDataset, apply_coherent_episode_aug  # noqa: E402
from domain_adaptation.features.cot import time_envelope  # noqa: E402
from domain_adaptation.features.geofree import _spectrum  # noqa: E402
from domain_adaptation.features.geofree2 import read_bins_interp  # noqa: E402
from domain_adaptation.features.physics_v2 import bsf as calc_bsf  # noqa: E402
from domain_adaptation.method import conformal_threshold  # noqa: E402
from domain_adaptation.models.p5_models import InContextCrossAttnTransformer, RefConditionedConvNeXt  # noqa: E402
from p5_path2_cache import _extract_stft_windows  # noqa: E402
from p5_path2_train import LABELED_SETS, supcon_loss  # noqa: E402
from safe_extract import extract_rar  # noqa: E402

FROZEN_DIR = Path("outputs/p5/frozen_v2")
EXAM_OUT = Path("outputs/p5/wp35_exam")
CLASS_NAMES = {1: "IR", 2: "OR", 3: "Ball", 4: "Cage"}


def train_frozen(seeds: list[int] = [0, 1, 2]) -> dict:
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip() if (Path(".git").exists()) else "unknown"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = BankStore.load(datasets=LABELED_SETS)
    X_dev = store.X.to(device)

    for arch, epochs, bs, lr in [("convnext", 12, 32, 4e-4), ("transformer", 30, 64, 5e-4)]:
        for seed in seeds:
            ckpt = FROZEN_DIR / f"{arch}_s{seed}.pt"
            if ckpt.is_file():
                continue
            torch.manual_seed(seed)
            np.random.seed(seed)
            ds = EpisodicTrainDataset(store, held_out_group=None, K=4, cg_prob=0.7, episodes_per_epoch=2048, seed=seed)
            model = (RefConditionedConvNeXt(5, len(store.groups)) if arch == "convnext"
                     else InContextCrossAttnTransformer(256, 4, 8, 5, len(store.groups))).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            steps = max(1, 2048 // bs)
            for ep in range(epochs):
                model.train()
                grl = min(0.3, 0.3 * (ep + 1) / max(1, epochs // 2))
                for _ in range(steps):
                    q_idx, s_idx, m, gm, lbl, rid = ds.sample_batch(bs)
                    q, s = X_dev[q_idx].float(), X_dev[s_idx].float()
                    m, gm, lbl, rid = m.to(device), gm.to(device), lbl.to(device), rid.to(device)
                    q, s, m, gm = apply_coherent_episode_aug(q, s, m, gm, geom_dropout=0.30, eq_std=1.2, awgn_std=0.12)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        out = model(q, s, m, gm, grl_lambda=grl)
                        loss = F.cross_entropy(out["logits"], lbl, label_smoothing=0.05)
                        loss = loss + 0.2 * F.cross_entropy(out["rig_logits"], rid)
                        loss = loss + 0.3 * supcon_loss(out["emb"].float(), lbl, temp=0.1)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
            torch.save(model.state_dict(), ckpt)
            print(f"[Frozen] Saved {ckpt}", flush=True)

    meta = {"git_sha": sha, "seeds": seeds, "n_groups": len(store.groups)}
    (FROZEN_DIR / "freeze_manifest.json").write_text(json.dumps(meta, indent=2))
    return meta


@torch.no_grad()
def score_path2_unit(
    stft_ref: np.ndarray,
    stft_neg: np.ndarray,
    stft_pos: np.ndarray,
    rpm: float,
    geom,
    arch: str,
    seeds: list[int],
    device: torch.device,
) -> dict:
    bpfo, bpfi, bsf_v, ftf, gmask = ((float(geom.bpfo), float(geom.bpfi), float(calc_bsf(geom)), float(geom.ftf), 1.0)
                                     if geom is not None else (0.0, 0.0, 0.0, 0.0, 0.0))
    rng = np.random.default_rng(0)
    lrpm = float(np.log(max(rpm, 10.0) / 1500.0))
    m_vec = torch.tensor([[lrpm, lrpm, bpfo, bpfi, bsf_v, ftf]], dtype=torch.float32, device=device)
    gm_t = torch.tensor([gmask], dtype=torch.float32, device=device)

    def _run_model(model, X_q: np.ndarray) -> np.ndarray:
        probs = []
        X_ref_t = torch.from_numpy(stft_ref).float().to(device)
        for i in range(0, len(X_q), 64):
            q = torch.from_numpy(X_q[i : i + 64]).float().to(device)
            B = q.size(0)
            s_idx = rng.integers(0, len(stft_ref), size=(B, 4))
            s = X_ref_t[s_idx]
            out = model(q, s, m_vec.expand(B, -1), gm_t.expand(B), grl_lambda=0.0)
            probs.append(F.softmax(out["logits"], dim=-1).cpu().numpy())
        return np.concatenate(probs, axis=0)

    p_ref_list, p_neg_list, p_pos_list = [], [], []
    for seed in seeds:
        model = (RefConditionedConvNeXt(5, 12) if arch == "convnext"
                 else InContextCrossAttnTransformer(256, 4, 8, 5, 12)).to(device)
        model.load_state_dict(torch.load(FROZEN_DIR / f"{arch}_s{seed}.pt", map_location=device))
        model.eval()
        p_ref_list.append(_run_model(model, stft_ref))
        p_neg_list.append(_run_model(model, stft_neg))
        p_pos_list.append(_run_model(model, stft_pos))

    p_ref = np.mean(p_ref_list, axis=0)
    p_neg = np.mean(p_neg_list, axis=0)
    p_pos = np.mean(p_pos_list, axis=0)

    a_ref = 1.0 - p_ref[:, 0]
    a_neg = 1.0 - p_neg[:, 0]
    a_pos = 1.0 - p_pos[:, 0]
    thr = conformal_threshold(a_ref, 0.10) if len(a_ref) >= 9 else float(np.quantile(a_ref, 0.90))
    auc = float(roc_auc_score(np.r_[np.zeros(len(a_neg)), np.ones(len(a_pos))], np.r_[a_neg, a_pos]))
    fa = float((a_neg > thr).mean())
    rec = float((a_pos > thr).mean())
    pred_cls = np.argmax(p_pos[:, 1:], axis=1) + 1
    maj_cls = int(np.bincount(pred_cls, minlength=5).argmax())
    return {"auc": auc, "fa": fa, "recall": rec, "pred_type": CLASS_NAMES.get(maj_cls, "?"),
            "pred_probs_4way": np.bincount(pred_cls, minlength=5)[1:].tolist()}


def score_path1_unit(sigs_ref: list[tuple[np.ndarray, float, float]],
                       sigs_neg: list[tuple[np.ndarray, float, float]],
                       sigs_pos: list[tuple[np.ndarray, float, float]]) -> dict:
    """Path 1 (v1.2 multi-band topk5) on the same recordings."""
    bands = [None, (500, 2000), (2000, 4000), (4000, 6500), (6500, 10000)]

    def _feat(sigs):
        rows = []
        for x, fs, rpm in sigs:
            win = int(min(fs, len(x)))
            for s in range(0, len(x) - win + 1, max(win // 2, 1)):
                w = x[s : s + win]
                b_vecs = []
                for b in bands:
                    if b is not None and b[1] >= fs / 2:
                        continue
                    env = time_envelope(w, fs, band_hz=b, whiten=True, squared=True)
                    f, sp = _spectrum(env, 1.0 / fs)
                    b_vecs.append(np.fromiter(read_bins_interp(f / (rpm / 60.0), sp).values(), dtype=np.float64, count=135))
                rows.append(np.concatenate(b_vecs))
        return np.stack(rows, axis=0)

    Xr, Xn, Xp = _feat(sigs_ref), _feat(sigs_neg), _feat(sigs_pos)
    mu, sd = np.mean(Xr, axis=0), np.std(Xr, axis=0)
    mask = sd > 1e-4

    def _topk5(X):
        z = np.where(mask[None, :], (X - mu[None, :]) / np.where(mask[None, :], sd[None, :], 1.0), -1e9)
        k = min(5, int(mask.sum()))
        return np.mean(np.partition(z, -k, axis=1)[:, -k:], axis=1)

    sr, sn, sp = _topk5(Xr), _topk5(Xn), _topk5(Xp)
    thr = conformal_threshold(sr, 0.10)
    auc = float(roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(len(sp))], np.r_[sn, sp]))
    return {"auc": auc, "fa": float((sn > thr).mean()), "recall": float((sp > thr).mean())}


def run_exam(seeds: list[int] = [0, 1, 2]) -> None:
    EXAM_OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    # 1. Wind Turbine (50 days, 97656 Hz, IR fault)
    wt_files = sorted(Path("/mnt/vault/datasets/wind_turbine/mathworks-github-main/raw").glob("data-*.mat"))
    print(f"[Exam] wind_turbine: {len(wt_files)} daily files", flush=True)
    wt_sigs, wt_stfts = [], []
    for fp in wt_files:
        m = sio.loadmat(fp)
        sig = m["vibration"].ravel().astype(np.float64)
        tach = m["tach"].ravel().astype(np.float64)
        rpm = float(60.0 / np.median(np.diff(tach))) if len(tach) > 2 else 1800.0
        wt_sigs.append((sig, 97656.0, rpm))
        _, stft = _extract_stft_windows(sig, 97656.0, rpm, None, {"win": 0})
        wt_stfts.append(stft)

    ref_s = np.concatenate(wt_stfts[:10], axis=0)
    neg_s = np.concatenate(wt_stfts[10:20], axis=0)
    pos_s = np.concatenate(wt_stfts[40:], axis=0)
    p1_wt = score_path1_unit(wt_sigs[:10], wt_sigs[10:20], wt_sigs[40:])
    results.append({"dataset": "wind_turbine", "unit": "HSS_bearing", "true_fault": "IR", "method": "Path1_v1.2_topk5", **p1_wt, "pred_type": "—"})
    for arch in ("convnext", "transformer"):
        p2 = score_path2_unit(ref_s, neg_s, pos_s, wt_sigs[0][2], None, arch, seeds, device)
        results.append({"dataset": "wind_turbine", "unit": "HSS_bearing", "true_fault": "IR", "method": f"Path2_{arch}", **p2})

    # 2. IMS (3 RTF tests, 20 kHz, 2000 rpm, Rexnord ZA-2115)
    ims_scratch = Path("/home/homa/work/scratch/ims_exam")
    if not (ims_scratch / "unpacked").is_dir():
        ims_scratch.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile("/mnt/vault/datasets/ims/nasa-legacy-ims-zip/raw/IMS.zip") as z:
            z.extractall(ims_scratch / "raw")
        for rar in sorted((ims_scratch / "raw").rglob("*.rar")):
            if "__MACOSX" in rar.parts or rar.name.startswith("._"):
                continue
            extract_rar(rar, ims_scratch / "unpacked" / rar.stem)

    # Locate Test 1, 2, 3 folders
    import re
    stamp = re.compile(r"^\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2}$")
    tmap = {"2003.10": 1, "2004.02": 2, "2004.03": 3}
    tdirs = {}
    for d in {p.parent for p in (ims_scratch / "unpacked").rglob("*") if p.is_file() and stamp.match(p.name) and "__MACOSX" not in p.parts}:
        first = sorted(p.name for p in d.iterdir() if stamp.match(p.name))[0]
        tdirs[tmap[first[:7]]] = d

    geom_ims = lookup("Rexnord ZA-2115")
    ims_cases = [(1, 2, "T1_B3", "IR"), (1, 3, "T1_B4", "Ball"), (2, 0, "T2_B1", "OR"), (3, 2, "T3_B3", "OR")]
    for tnum, col, uname, tfault in ims_cases:
        files = sorted(p for p in tdirs[tnum].iterdir() if stamp.match(p.name))
        # Subsample evenly to ~100 files for fast one-shot scoring while covering full RTF
        n_tot = len(files)
        idx_ref = np.linspace(0, min(149, n_tot - 1), 25, dtype=int)
        idx_neg = np.linspace(150, min(299, n_tot - 1), 25, dtype=int)
        idx_pos = np.linspace(int(0.85 * n_tot), n_tot - 1, 25, dtype=int)

        def _load_idx(idxs):
            sigs, stfts = [], []
            for ii in idxs:
                x = np.loadtxt(files[ii])[:, col].astype(np.float64)
                sigs.append((x, 20000.0, 2000.0))
                _, st = _extract_stft_windows(x, 20000.0, 2000.0, None, {"win": 0})
                stfts.append(st)
            return sigs, np.concatenate(stfts, axis=0)

        s_ref, st_ref = _load_idx(idx_ref)
        s_neg, st_neg = _load_idx(idx_neg)
        s_pos, st_pos = _load_idx(idx_pos)
        p1 = score_path1_unit(s_ref, s_neg, s_pos)
        results.append({"dataset": "ims", "unit": uname, "true_fault": tfault, "method": "Path1_v1.2_topk5", **p1, "pred_type": "—"})
        for arch in ("convnext", "transformer"):
            p2 = score_path2_unit(st_ref, st_neg, st_pos, 2000.0, geom_ims, arch, seeds, device)
            results.append({"dataset": "ims", "unit": uname, "true_fault": tfault, "method": f"Path2_{arch}", **p2})
        print(f"[Exam] ims {uname} ({tfault}) scored", flush=True)

    df = pd.DataFrame(results)
    df.to_csv(EXAM_OUT / "sealed_exam_results.csv", index=False, float_format="%.4f")
    print("\n=== WP35 SEALED FINAL EXAM (ONE-SHOT) ===")
    print(df[["dataset", "unit", "true_fault", "method", "auc", "fa", "recall", "pred_type"]].to_string(index=False))


def main() -> None:
    train_frozen([0, 1, 2])
    run_exam([0, 1, 2])


if __name__ == "__main__":
    main()
