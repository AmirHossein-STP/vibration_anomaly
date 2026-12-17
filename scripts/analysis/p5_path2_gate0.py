"""Path 2 Gate 0: Verify zero cross-group leakage, balanced rig sampling, and >500 episodes/sec on RTX 3090.

Usage:
    python scripts/analysis/p5_path2_gate0.py
"""
from __future__ import annotations

import sys
import time
from collections import Counter

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
from domain_adaptation.data.p5_episodic import (  # noqa: E402
    EVAL_GROUPS,
    BankStore,
    EpisodicTrainDataset,
    apply_coherent_episode_aug,
)


LABELED_SETS = [
    "cwru", "paderborn", "sqv_hr", "mafaulda_hr", "mfpt",
    "dirg_hr_full", "saarland_hr_full", "sdust_hr_full", "jnu_hr",
    "nln_emp", "upm_a_hr", "upm_b_hr", "upm_c_hr", "arkansas", "seu",
]


def main() -> None:
    t0 = time.time()
    store = BankStore.load(datasets=LABELED_SETS)
    print(f"Loaded BankStore: {len(store.meta)} windows, {len(store.groups)} groups in {time.time() - t0:.1f}s")
    print(store.meta.groupby(["group", "dataset"])["label"].agg(["count", lambda s: (s == 0).sum(), lambda s: (s > 0).sum()]).rename(columns={"<lambda_0>": "healthy", "<lambda_1>": "faulty"}).to_string())

    # 1. Leakage check
    held_out = "G01_cwru"
    ds = EpisodicTrainDataset(store, held_out_group=held_out, K=8, cg_prob=0.7, episodes_per_epoch=4096)
    assert held_out not in ds.train_groups, "LEAKAGE: held_out_group in train_groups!"
    print(f"\nLeakage check PASS: {held_out} excluded; {len(ds.train_groups)} train groups, {len(ds.rig_list)} units.")

    # 2. Balanced sampling check
    rig_counts = Counter()
    lbl_counts = Counter()
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Warmup
    it = iter(loader)
    _ = next(it)

    t1 = time.time()
    n_ep = 0
    for q, s, m, gm, lbl, rid in loader:
        q = q.to(device, non_blocking=True)
        s = s.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)
        gm = gm.to(device, non_blocking=True)
        q_aug, s_aug, m_aug, gm_aug = apply_coherent_episode_aug(q, s, m, gm)
        for r in rid.tolist():
            rig_counts[store.groups[r]] += 1
        for l in lbl.tolist():
            lbl_counts[l] += 1
        n_ep += len(q)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t1
    eps_per_sec = n_ep / dt
    print(f"\nThroughput on {device}: {n_ep} episodes in {dt:.2f}s -> {eps_per_sec:.1f} episodes/sec (Gate 0 > 500: {'PASS' if eps_per_sec > 500 else 'FAIL'})")
    print("Group sample counts:", dict(sorted(rig_counts.items())))
    print("Label sample counts:", dict(sorted(lbl_counts.items())))


if __name__ == "__main__":
    main()
