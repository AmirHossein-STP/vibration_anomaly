"""Hybrid Zero-Shot Detection + Fault Typing Pipeline (v2.0 Baseline).

Combines:
  1. Geometry-free detection: Path 1 v1.2_topk5 (multi-band whitened envelope order-bins
     with conformal threshold) + optional frozen Path 2 RefConditionedConvNeXt checkpoints.
  2. Geometry-aligned typing: ZeroShotFaultTyper (WP32 v17, shape_44 + top2_bctr + ens50)
     for detected windows when bearing geometry is known, with confidence margin gating.
  3. Automatic geometry-free fallback when bearing geometry is unknown (geom=None).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from domain_adaptation.bearings import BearingGeometry
from domain_adaptation.features.cot import time_envelope
from domain_adaptation.features.geofree import _spectrum
from domain_adaptation.features.geofree2 import read_bins_interp
from domain_adaptation.method import conformal_threshold
from domain_adaptation.zero_shot_typer import (
    DEFAULT_BANDS,
    FAULT_CLASSES,
    ZeroShotFaultTyper,
    build_shape44_features,
    extract_window_orders,
)

P1_BANDS: list[tuple[float, float] | None] = [
    None,
    (500.0, 2000.0),
    (2000.0, 4000.0),
    (4000.0, 6500.0),
    (6500.0, 16000.0),
    (16000.0, 48000.0),
]


def extract_path1_bins(
    signal: np.ndarray,
    fs_hz: float,
    rpm: float,
    bands: list[tuple[float, float] | None] = P1_BANDS,
) -> np.ndarray:
    """Extract concatenated Path 1 v1.2 order-bin features (135 * B_active,) for one window.

    Uses channel 0 if multi-channel (or max across channels per bin).
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig[:, None]
    f_shaft = float(rpm) / 60.0
    ch_vecs = []
    for ch in range(sig.shape[1]):
        w = sig[:, ch]
        b_vecs = []
        for b in bands:
            if b is not None and b[1] >= 0.5 * fs_hz:
                continue
            env = time_envelope(w, fs_hz, band_hz=b, whiten=True, squared=True)
            f, sp = _spectrum(env, 1.0 / fs_hz)
            b_vecs.append(np.fromiter(read_bins_interp(f / f_shaft, sp).values(), dtype=np.float64, count=135))
        ch_vecs.append(np.concatenate(b_vecs))
    return np.max(np.stack(ch_vecs, axis=0), axis=0)


class Path1TopK5Detector:
    """Geometry-free multi-band top-k5 anomaly detector with cross-fitted conformal calibration."""

    def __init__(self, alpha: float = 0.10, topk: int = 5) -> None:
        self.alpha = alpha
        self.topk = topk

    def _topk_scores(self, X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        mask = sd > 1e-4
        z = np.where(mask[None, :], (X - mu[None, :]) / np.where(mask[None, :], sd[None, :], 1.0), -1e9)
        k = min(self.topk, max(1, int(mask.sum())))
        return np.mean(np.partition(z, -k, axis=1)[:, -k:], axis=1)

    def score_windows(
        self,
        healthy_windows: list[np.ndarray],
        target_windows: list[np.ndarray],
        fs_hz: float,
        rpm: float,
    ) -> tuple[np.ndarray, float]:
        """Return (anomaly_scores_target, conformal_threshold) from raw windows."""
        Xr = np.stack([extract_path1_bins(w, fs_hz, rpm) for w in healthy_windows], axis=0)
        Xt = np.stack([extract_path1_bins(w, fs_hz, rpm) for w in target_windows], axis=0)

        n_r = len(Xr)
        if n_r >= 6:
            n_folds = min(5, n_r)
            sr = np.empty(n_r, dtype=np.float64)
            folds = np.array_split(np.arange(n_r), n_folds)
            for idx in folds:
                tr_mask = np.ones(n_r, dtype=bool)
                tr_mask[idx] = False
                mu_f = np.mean(Xr[tr_mask], axis=0)
                sd_f = np.std(Xr[tr_mask], axis=0)
                sr[idx] = self._topk_scores(Xr[idx], mu_f, sd_f)
        else:
            sr = self._topk_scores(Xr, np.mean(Xr, axis=0), np.std(Xr, axis=0))

        mu = np.mean(Xr, axis=0)
        sd = np.std(Xr, axis=0)
        st = self._topk_scores(Xt, mu, sd)
        thr = float(conformal_threshold(sr, self.alpha))
        if not np.isfinite(thr):
            thr = float(np.max(sr))
        return st, thr


@dataclass
class HybridResult:
    is_faulty: np.ndarray
    anomaly_score: np.ndarray
    anomaly_threshold: float
    probs: np.ndarray | None
    confident_mask: np.ndarray
    window_preds: np.ndarray
    summary_label: str
    summary_probs: np.ndarray | None
    mode: str  # "hybrid_typed" or "geometry_free_fallback"


class HybridDiagnosisPipeline:
    """v2.1 Hybrid Detection + Zero-Shot Fault Typing Pipeline."""

    def __init__(
        self,
        typer: ZeroShotFaultTyper | None = None,
        detector: Path1TopK5Detector | None = None,
        det_z_thr: float = 2.5,
        margin_thr: float = 0.15,
        gate_mode: str = "decoupled",
    ) -> None:
        self.typer = typer
        self.detector = detector or Path1TopK5Detector(alpha=0.10, topk=5)
        self.det_z_thr = det_z_thr
        self.margin_thr = margin_thr
        self.gate_mode = gate_mode

    def diagnose(
        self,
        healthy_windows: list[np.ndarray],
        target_windows: list[np.ndarray],
        fs_hz: float,
        rpm: float,
        geom: BearingGeometry | None = None,
    ) -> HybridResult:
        """Run end-to-end detection and (when geom is known) zero-shot fault typing."""
        p1_scores, p1_thr = self.detector.score_windows(healthy_windows, target_windows, fs_hz, rpm)
        p1_det = p1_scores > p1_thr

        if geom is None or self.typer is None:
            n_t = len(target_windows)
            win_preds = np.where(p1_det, -2, 0)  # -2 = Fault (Unknown Geometry), 0 = Healthy
            sum_lbl = "Fault (Unknown Geometry)" if p1_det.any() else "Healthy/Undetected"
            return HybridResult(
                is_faulty=p1_det,
                anomaly_score=p1_scores,
                anomaly_threshold=p1_thr,
                probs=None,
                confident_mask=np.zeros(n_t, dtype=bool),
                window_preds=win_preds,
                summary_label=sum_lbl,
                summary_probs=None,
                mode="geometry_free_fallback",
            )

        rh = np.stack([extract_window_orders(w, fs_hz, rpm, geom) for w in healthy_windows], axis=0)
        rt = np.stack([extract_window_orders(w, fs_hz, rpm, geom) for w in target_windows], axis=0)
        tres = self.typer.predict(rh, rt, det_thr=self.det_z_thr, margin_thr=self.margin_thr)

        if self.gate_mode == "decoupled":
            det_mask = p1_det | tres.det_mask
            type_eligible = tres.det_mask
        elif self.gate_mode == "union":
            det_mask = p1_det | tres.det_mask
            type_eligible = det_mask
        elif self.gate_mode == "order_only":
            det_mask = tres.det_mask
            type_eligible = tres.det_mask
        elif self.gate_mode == "p1_only":
            det_mask = p1_det
            type_eligible = p1_det
        else:
            raise ValueError(f"Unknown gate_mode: {self.gate_mode}")

        psort = np.sort(tres.probs, axis=1)
        margin = psort[:, -1] - psort[:, -2]
        conf_mask = type_eligible & (margin >= self.margin_thr)
        raw_cls = np.argmax(tres.probs, axis=1) + 1
        win_preds = np.where(~det_mask, 0, np.where(conf_mask, raw_cls, -1))

        if conf_mask.any():
            sum_probs = tres.probs[conf_mask].mean(axis=0)
            sum_lbl = FAULT_CLASSES[int(np.argmax(sum_probs) + 1)]
        elif type_eligible.any():
            sum_probs = tres.probs[type_eligible].mean(axis=0)
            s_sorted = np.sort(sum_probs)
            sum_lbl = FAULT_CLASSES[int(np.argmax(sum_probs) + 1)] if (s_sorted[-1] - s_sorted[-2]) >= self.margin_thr else "Abstain"
        elif det_mask.any():
            sum_probs = tres.probs[det_mask].mean(axis=0)
            sum_lbl = "Fault (Unresolved Type)"
        else:
            sum_probs = np.zeros(3, dtype=np.float32)
            sum_lbl = "Healthy/Undetected"

        return HybridResult(
            is_faulty=det_mask,
            anomaly_score=np.maximum(p1_scores / max(p1_thr, 1e-4), tres.det_score / max(self.det_z_thr, 1e-4)),
            anomaly_threshold=1.0,
            probs=tres.probs,
            confident_mask=conf_mask,
            window_preds=win_preds,
            summary_label=sum_lbl,
            summary_probs=sum_probs,
            mode="hybrid_typed",
        )

    def save(self, path: str | Path) -> None:
        """Persist pipeline config and trained ZeroShotFaultTyper to a single checkpoint."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "det_z_thr": self.det_z_thr,
            "margin_thr": self.margin_thr,
            "gate_mode": self.gate_mode,
            "detector_alpha": self.detector.alpha,
            "detector_topk": self.detector.topk,
            "typer": None if self.typer is None else {
                "in_dim": self.typer.in_dim,
                "n_seeds": self.typer.n_seeds,
                "state_dicts": [m.state_dict() for m in self.typer.models],
                "class_samples": self.typer.class_samples,
            },
        }
        torch.save(payload, p)

    @classmethod
    def load(cls, path: str | Path) -> "HybridDiagnosisPipeline":
        """Load a saved HybridDiagnosisPipeline checkpoint."""
        from domain_adaptation.zero_shot_typer import CosineMLP

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        typer = None
        if ckpt.get("typer") is not None:
            td = ckpt["typer"]
            typer = ZeroShotFaultTyper(in_dim=td["in_dim"], n_seeds=td["n_seeds"])
            typer.class_samples = td["class_samples"]
            typer.models = []
            for sd in td["state_dicts"]:
                m = CosineMLP(typer.in_dim, n_cls=3)
                m.load_state_dict(sd)
                m.eval()
                typer.models.append(m)
        detector = Path1TopK5Detector(alpha=ckpt["detector_alpha"], topk=ckpt["detector_topk"])
        return cls(
            typer=typer,
            detector=detector,
            det_z_thr=ckpt["det_z_thr"],
            margin_thr=ckpt["margin_thr"],
            gate_mode=ckpt["gate_mode"],
        )
