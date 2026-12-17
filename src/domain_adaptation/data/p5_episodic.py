"""Path 2 Episodic Dataset, Coherent Transfer-Path Randomization, and LOGO Evaluator.

Loads pre-extracted (2, 64, 64) float16 multi-resolution log-STFTs from
/home/homa/work/cache_p2_stft/ into RAM (~1-2 GB) for >1000 episodes/sec
throughput on RTX 3090.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

STFT_DIR = Path("/home/homa/work/cache_p2_stft")

# Scorable groups with healthy + labeled single-fault data (0..4)
EVAL_GROUPS = [
    "G01_cwru",
    "G02_paderborn",
    "G03_spectraquest",
    "G05_mfpt",
    "G10_dirg",
    "G12_saarland",
    "G15_sdust",
    "G16_jnu",
    "G17_nln_emp",
    "G18_upm",
    "G20_arkansas",
    "G21_seu",
]


@dataclass
class BankStore:
    """In-memory store of all STFT windows and metadata for fast episodic sampling."""
    X: torch.Tensor          # (N_total, 2, 64, 64) float16 in CPU RAM
    meta: pd.DataFrame       # N_total rows with global integer index
    groups: list[str]        # sorted unique groups
    group_to_id: dict[str, int]

    @classmethod
    def load(cls, cache_dir: Path = STFT_DIR, datasets: list[str] | None = None) -> "BankStore":
        metas, xs = [], []
        offset = 0
        for mp in sorted(cache_dir.glob("*_meta.parquet")):
            ds = mp.name.replace("_meta.parquet", "")
            if datasets is not None and ds not in datasets:
                continue
            npzp = cache_dir / f"{ds}.npz"
            if not npzp.is_file():
                continue
            df = pd.read_parquet(mp)
            x = np.load(npzp)["X_stft"]
            assert len(df) == len(x), f"{ds}: len mismatch {len(df)} vs {len(x)}"
            df = df.copy()
            df["global_idx"] = np.arange(offset, offset + len(df), dtype=np.int64)
            offset += len(df)
            metas.append(df)
            xs.append(torch.from_numpy(x))

        meta = pd.concat(metas, ignore_index=True)
        # Paderborn KAt bearings are recorded per bearing code (K001 healthy, KA/KI/KB faulty);
        # group them under one rig unit so healthy K001..K006 serve as support for KA/KI/KB.
        meta.loc[meta["dataset"] == "paderborn", "unit"] = "paderborn/rig"
        X = torch.cat(xs, dim=0)
        groups = sorted(meta["group"].unique().tolist())
        return cls(X=X, meta=meta, groups=groups, group_to_id={g: i for i, g in enumerate(groups)})


class EpisodicTrainDataset(Dataset):
    """Balanced-rig episodic sampler for training with SC/CG support sets.

    Each item returns:
      query: (2, 64, 64) float32
      support: (K, 2, 64, 64) float32
      meta_vec: (6,) float32 = [log_rpm_q, log_rpm_s, bpfo, bpfi, bsf, ftf]
      geom_mask: scalar float32 (1.0 if geometry known, 0.0 otherwise)
      label: int64 in {0, 1, 2, 3, 4}
      rig_id: int64 (for source-only rig-adversarial GRL)
    """

    def __init__(
        self,
        store: BankStore,
        held_out_group: str | None,
        K: int = 8,
        cg_prob: float = 0.7,
        episodes_per_epoch: int = 8192,
        seed: int = 0,
    ) -> None:
        self.store = store
        self.K = K
        self.cg_prob = cg_prob
        self.episodes_per_epoch = episodes_per_epoch
        self.rng = np.random.default_rng(seed)

        m = store.meta
        # Keep only labeled single-fault/healthy windows (0..4) outside held_out_group
        keep = (m["label"] >= 0) & (m["label"] <= 4)
        if held_out_group is not None:
            keep = keep & (m["group"] != held_out_group)
        sub = m[keep]

        # Build index: group -> unit -> {cond: healthy_indices}, {label: [(cond, indices), ...]}
        self.rig_list: list[dict] = []
        self.train_groups: list[str] = []
        self.group_rigs: dict[str, list[int]] = {}

        for grp, gdf in sub.groupby("group"):
            rigs_in_grp = []
            for unit, udf in gdf.groupby("unit"):
                h_df = udf[udf["label"] == 0]
                if len(h_df) < 2:
                    continue
                h_by_cond = {c: cdf["global_idx"].to_numpy() for c, cdf in h_df.groupby("condition")}
                q_by_lbl: dict[int, list[tuple[str, np.ndarray]]] = {}
                for lbl, ldf in udf.groupby("label"):
                    q_by_lbl[int(lbl)] = [(c, cdf["global_idx"].to_numpy()) for c, cdf in ldf.groupby("condition")]
                if not q_by_lbl:
                    continue
                row0 = udf.iloc[0]
                geom = np.array([row0["bpfo"], row0["bpfi"], row0["bsf"], row0["ftf"]], dtype=np.float32)
                gmask = float(row0["geom_mask"])
                # Precompute condition -> median rpm
                cond_rpm = udf.groupby("condition")["rpm"].median().to_dict()
                rid = len(self.rig_list)
                self.rig_list.append({
                    "group": grp,
                    "unit": unit,
                    "rig_id": store.group_to_id[grp],
                    "h_by_cond": h_by_cond,
                    "h_conds": list(h_by_cond.keys()),
                    "q_by_lbl": q_by_lbl,
                    "labels": list(q_by_lbl.keys()),
                    "geom": geom,
                    "gmask": gmask,
                    "cond_rpm": cond_rpm,
                })
                rigs_in_grp.append(rid)
            if rigs_in_grp:
                self.train_groups.append(grp)
                self.group_rigs[grp] = rigs_in_grp

    def __len__(self) -> int:
        return self.episodes_per_epoch

    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast index-only batch sampling (use with GPU-resident store.X)."""
        q_idx_l = np.empty(batch_size, dtype=np.int64)
        s_idx_l = np.empty((batch_size, self.K), dtype=np.int64)
        meta_l = np.empty((batch_size, 6), dtype=np.float32)
        gmask_l = np.empty(batch_size, dtype=np.float32)
        lbl_l = np.empty(batch_size, dtype=np.int64)
        rid_l = np.empty(batch_size, dtype=np.int64)

        n_grp = len(self.train_groups)
        g_choices = self.rng.integers(n_grp, size=batch_size)
        for i in range(batch_size):
            grp = self.train_groups[g_choices[i]]
            rids = self.group_rigs[grp]
            rig = self.rig_list[rids[self.rng.integers(len(rids))]]
            lbl = rig["labels"][self.rng.integers(len(rig["labels"]))]
            cond_list = rig["q_by_lbl"][lbl]
            q_cond, q_pool = cond_list[self.rng.integers(len(cond_list))]
            q_idx = int(q_pool[self.rng.integers(len(q_pool))])

            h_conds = rig["h_conds"]
            other_conds = [c for c in h_conds if c != q_cond]
            if other_conds and self.rng.random() < self.cg_prob:
                s_cond = other_conds[self.rng.integers(len(other_conds))]
            elif q_cond in rig["h_by_cond"]:
                s_cond = q_cond
            else:
                s_cond = h_conds[self.rng.integers(len(h_conds))]

            s_pool = rig["h_by_cond"][s_cond]
            if lbl == 0 and s_cond == q_cond and len(s_pool) > 1:
                s_pool = s_pool[s_pool != q_idx]
            s_idx = self.rng.choice(s_pool, size=self.K, replace=len(s_pool) < self.K)

            rpm_q = float(rig["cond_rpm"].get(q_cond, 1500.0) or 1500.0)
            rpm_s = float(rig["cond_rpm"].get(s_cond, 1500.0) or 1500.0)
            q_idx_l[i] = q_idx
            s_idx_l[i] = s_idx
            meta_l[i, 0] = np.log(max(rpm_q, 10.0) / 1500.0)
            meta_l[i, 1] = np.log(max(rpm_s, 10.0) / 1500.0)
            meta_l[i, 2:] = rig["geom"]
            gmask_l[i] = rig["gmask"]
            lbl_l[i] = lbl
            rid_l[i] = rig["rig_id"]

        return (
            q_idx_l,
            s_idx_l,
            torch.from_numpy(meta_l),
            torch.from_numpy(gmask_l),
            torch.from_numpy(lbl_l),
            torch.from_numpy(rid_l),
        )

    def __getitem__(self, idx: int):
        # 1. Sample source group uniformly (prevents huge datasets from dominating)
        grp = self.train_groups[self.rng.integers(len(self.train_groups))]
        rids = self.group_rigs[grp]
        rig = self.rig_list[rids[self.rng.integers(len(rids))]]

        # 2. Sample label uniformly from available labels on this unit
        lbl = rig["labels"][self.rng.integers(len(rig["labels"]))]
        cond_list = rig["q_by_lbl"][lbl]
        q_cond, q_pool = cond_list[self.rng.integers(len(cond_list))]
        q_idx = int(q_pool[self.rng.integers(len(q_pool))])

        # 3. Sample K healthy support windows (CG when possible with prob cg_prob)
        h_conds = rig["h_conds"]
        other_conds = [c for c in h_conds if c != q_cond]
        if other_conds and self.rng.random() < self.cg_prob:
            s_cond = other_conds[self.rng.integers(len(other_conds))]
        elif q_cond in rig["h_by_cond"]:
            s_cond = q_cond
        else:
            s_cond = h_conds[self.rng.integers(len(h_conds))]

        s_pool = rig["h_by_cond"][s_cond]
        # Avoid exact same window if lbl == 0 and s_cond == q_cond
        if lbl == 0 and s_cond == q_cond and len(s_pool) > 1:
            s_pool = s_pool[s_pool != q_idx]
        s_idx = self.rng.choice(s_pool, size=self.K, replace=len(s_pool) < self.K)

        q_x = self.store.X[q_idx].float()
        s_x = self.store.X[s_idx].float()

        rpm_q = float(rig["cond_rpm"].get(q_cond, 1500.0) or 1500.0)
        rpm_s = float(rig["cond_rpm"].get(s_cond, 1500.0) or 1500.0)
        meta_vec = torch.tensor([
            np.log(max(rpm_q, 10.0) / 1500.0),
            np.log(max(rpm_s, 10.0) / 1500.0),
            *rig["geom"],
        ], dtype=torch.float32)

        return (
            q_x,
            s_x,
            meta_vec,
            torch.tensor(rig["gmask"], dtype=torch.float32),
            torch.tensor(lbl, dtype=torch.long),
            torch.tensor(rig["rig_id"], dtype=torch.long),
        )


def apply_coherent_episode_aug(
    q_x: torch.Tensor,       # (B, 2, 64, 64)
    s_x: torch.Tensor,       # (B, K, 2, 64, 64)
    meta_vec: torch.Tensor,  # (B, 6)
    gmask: torch.Tensor,     # (B,)
    geom_dropout: float = 0.30,
    eq_std: float = 1.2,
    awgn_std: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-batched Coherent Transfer-Path Randomization + Geometry-Token Dropout.

    Generates a smooth random frequency-response curve H_rand(f) per episode
    and adds the EXACT same log-gain curve to both query and all K support windows.
    """
    B, K, C, F, T = s_x.shape
    device = q_x.device

    # Smooth random EQ curve along frequency axis (64 bins) via cosine basis
    freqs = torch.linspace(0, np.pi, F, device=device).view(1, 1, F)  # (1, 1, F)
    n_harm = 5
    coeffs = torch.randn(B, n_harm, 1, device=device) * (eq_std / np.sqrt(n_harm))
    ks = torch.arange(1, n_harm + 1, device=device, dtype=torch.float32).view(1, n_harm, 1)
    h_rand = (coeffs * torch.cos(ks * freqs)).sum(dim=1)  # (B, F)

    q_aug = q_x + h_rand.view(B, 1, F, 1)
    s_aug = s_x + h_rand.view(B, 1, 1, F, 1)

    # Small independent AWGN / noise-floor jitter
    if awgn_std > 0:
        q_aug = q_aug + torch.randn_like(q_aug) * awgn_std
        s_aug = s_aug + torch.randn_like(s_aug) * awgn_std

    # Geometry-Token Dropout (30%)
    if geom_dropout > 0:
        drop = (torch.rand(B, device=device) < geom_dropout).float()
        keep = 1.0 - drop
        meta_out = meta_vec.clone()
        meta_out[:, 2:] = meta_out[:, 2:] * keep.unsqueeze(1)
        gmask_out = gmask * keep
    else:
        meta_out = meta_vec
        gmask_out = gmask

    return q_aug, s_aug, meta_out, gmask_out


def build_eval_episodes(
    store: BankStore,
    held_out_group: str,
    regime: str = "CG",  # "SC" or "CG"
    K: int = 8,
    max_per_cond: int = 200,
    seed: int = 0,
) -> dict | None:
    """Deterministic zero-leakage evaluation episodes for a held-out LOGO group."""
    rng = np.random.default_rng(seed)
    m = store.meta
    gdf = m[(m["group"] == held_out_group) & (m["label"] >= 0) & (m["label"] <= 4)]
    if gdf.empty:
        return None

    q_idx_list, s_idx_list, meta_list, gmask_list, lbl_list, unit_list = [], [], [], [], [], []
    for unit, udf in gdf.groupby("unit"):
        h = udf[udf["label"] == 0]
        f = udf[udf["label"] > 0]
        if h.empty or f.empty:
            continue

        # Lowest nominal speed condition as R (for CG)
        cond_speeds = h.groupby("condition")["rpm_nominal"].first().fillna(h.groupby("condition")["rpm"].median())
        R_cond = str(cond_speeds.idxmin())
        h_R = h[(h["condition"] == R_cond) & (h["half"] == 1)]
        if h_R.empty:
            h_R = h[h["condition"] == R_cond]

        row0 = udf.iloc[0]
        geom = [float(row0["bpfo"]), float(row0["bpfi"]), float(row0["bsf"]), float(row0["ftf"])]
        gmask = float(row0["geom_mask"])

        for c, cdf in udf.groupby("condition"):
            if regime == "CG" and c == R_cond and len(cond_speeds) > 1:
                continue
            if regime == "SC":
                h_ref = cdf[(cdf["label"] == 0) & (cdf["half"] == 1)]
                if h_ref.empty:
                    h_ref = cdf[cdf["label"] == 0]
            else:
                h_ref = h_R
            if h_ref.empty:
                continue

            s_pool = h_ref["global_idx"].to_numpy()
            rpm_s = float(h_ref["rpm"].median() or 1500.0)

            # Query negatives (half == 2 if available) and positives
            q_neg = cdf[(cdf["label"] == 0) & (cdf["half"] == 2)]
            if q_neg.empty and regime == "CG" and c != R_cond:
                q_neg = cdf[cdf["label"] == 0]
            q_pos = cdf[cdf["label"] > 0]

            for q_sub in (q_neg, q_pos):
                if q_sub.empty:
                    continue
                if len(q_sub) > max_per_cond:
                    sel = np.sort(rng.choice(len(q_sub), max_per_cond, replace=False))
                    q_sub = q_sub.iloc[sel]
                for _, qr in q_sub.iterrows():
                    s_sel = rng.choice(s_pool, size=K, replace=len(s_pool) < K)
                    rpm_q = float(qr["rpm"] or 1500.0)
                    q_idx_list.append(int(qr["global_idx"]))
                    s_idx_list.append(s_sel)
                    meta_list.append([
                        np.log(max(rpm_q, 10.0) / 1500.0),
                        np.log(max(rpm_s, 10.0) / 1500.0),
                        *geom,
                    ])
                    gmask_list.append(gmask)
                    lbl_list.append(int(qr["label"]))
                    unit_list.append(unit)

    if not q_idx_list:
        return None
    return {
        "q_idx": np.array(q_idx_list, dtype=np.int64),
        "s_idx": np.stack(s_idx_list, axis=0),
        "meta_vec": torch.tensor(meta_list, dtype=torch.float32),
        "gmask": torch.tensor(gmask_list, dtype=torch.float32),
        "label": np.array(lbl_list, dtype=np.int64),
        "unit": np.array(unit_list),
    }
