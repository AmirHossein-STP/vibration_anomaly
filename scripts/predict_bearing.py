"""Production CLI for Zero-Shot Bearing Anomaly Detection & Fault Typing (v2.1).

Usage:
    python scripts/predict_bearing.py \
        --healthy path/to/healthy_windows.npy \
        --target path/to/target_windows.npy \
        --fs 20000 --rpm 1800 \
        --bearing "SKF 6205-2RS JEM" \
        --checkpoint outputs/checkpoints/hybrid_v21_typer.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from domain_adaptation.bearings import lookup
from domain_adaptation.hybrid_pipeline import HybridDiagnosisPipeline


def load_windows(path: Path) -> list[np.ndarray]:
    """Load vibration windows from a .npy/.npz file or a directory of .npy/.csv files."""
    if path.is_dir():
        files = sorted(list(path.glob("*.npy")) + list(path.glob("*.csv")) + list(path.glob("*.txt")))
        if not files:
            raise FileNotFoundError(f"No .npy/.csv/.txt files found in {path}")
        return [np.load(f) if f.suffix == ".npy" else np.loadtxt(f, dtype=np.float64) for f in files]
    if path.suffix == ".npy":
        arr = np.load(path)
        return [arr] if arr.ndim <= 2 else [arr[i] for i in range(len(arr))]
    if path.suffix == ".npz":
        z = np.load(path)
        arr = z[list(z.keys())[0]]
        return [arr] if arr.ndim <= 2 else [arr[i] for i in range(len(arr))]
    arr = np.loadtxt(path, dtype=np.float64)
    return [arr]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--healthy", type=Path, required=True, help="Healthy reference windows (.npy/.npz/.csv or dir)")
    ap.add_argument("--target", type=Path, required=True, help="Target machine windows (.npy/.npz/.csv or dir)")
    ap.add_argument("--fs", type=float, required=True, help="Sampling rate in Hz")
    ap.add_argument("--rpm", type=float, required=True, help="Shaft speed in RPM")
    ap.add_argument("--bearing", type=str, default=None, help="Bearing designation (omit for geometry-free fallback)")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "outputs" / "checkpoints" / "hybrid_v21_typer.pt",
        help="Path to HybridDiagnosisPipeline v2.1 checkpoint",
    )
    args = ap.parse_args()

    pipe = HybridDiagnosisPipeline.load(args.checkpoint) if args.checkpoint.exists() else HybridDiagnosisPipeline(typer=None)
    geom = lookup(args.bearing) if args.bearing else None
    healthy = load_windows(args.healthy)
    target = load_windows(args.target)

    res = pipe.diagnose(healthy, target, fs_hz=args.fs, rpm=args.rpm, geom=geom)
    out = {
        "mode": res.mode,
        "summary_label": res.summary_label,
        "n_windows": int(len(target)),
        "n_faulty": int(res.is_faulty.sum()),
        "n_confident": int(res.confident_mask.sum()),
        "anomaly_threshold": float(res.anomaly_threshold),
        "mean_anomaly_score": float(np.mean(res.anomaly_score)),
        "max_anomaly_score": float(np.max(res.anomaly_score)),
        "summary_probs": None if res.summary_probs is None else {
            "IR": round(float(res.summary_probs[0]), 4),
            "OR": round(float(res.summary_probs[1]), 4),
            "Ball": round(float(res.summary_probs[2]), 4),
        },
        "window_preds": [int(x) for x in res.window_preds],
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
