# Note 56 — End-to-End `ZeroShotFaultTyper` Package & CWRU Ball Diagnostic

**Date:** 2026-12-23  
**Module:** `src/domain_adaptation/zero_shot_typer.py`  
**Tests:** `tests/test_zero_shot_typer.py` (`1 passed in 3.97s`)

---

## 1. CWRU `Ball` Diagnostic
Inspecting `SC_CACHE / cwru.npz` (`SKF 6205-2RS JEM`) showed that CWRU `Ball` (`label=3`) windows exhibit strong **`bpfo1=4.06`, `bpfo2=3.80`, `bpfo3=3.27`** and weak `bsf1=1.17`, `bsf2=1.14` (`bsf3=3.23`), consistent with the well-known Smith & Randall (MSSP 2015) finding on CWRU ball-fault recordings. No code or geometry bug is present.

---

## 2. Packaged End-to-End Inference Pipeline (`ZeroShotFaultTyper`)
Implemented in `src/domain_adaptation/zero_shot_typer.py`:
1. **`extract_window_orders(signal, fs_hz, rpm, geom)`:** Computes `(C, B, 48)` fault-order-masked local log-SNR features across `[None, 500–2000, 2000–4000, 4000–6500]` Hz.
2. **`build_shape44_features(z_ch, ch_mode="top2", band_center=True)`:** Applies `top2` channel consensus, per-band cross-order centering, `2×BSF` parity scaling, and L2-normalized 24-order SNR shape (`44` dims) + `det_score`.
3. **`ZeroShotFaultTyper`:**
   - `.fit(X_tr, y_tr, g_tr)` trains the 5-seed `CosineMLP` + stores class pools for healthy-adapted prototype matching (`wp32c`).
   - `.predict(raw_healthy, raw_target, det_thr=2.5, margin_thr=0.30)` returns `TypingResult` (`probs`, `det_mask`, `confident_mask`, `window_preds` with `0=Healthy/Undetected`, `-1=Abstain`, `1=IR`, `2=OR`, `3=Ball`, and recording-level `summary_label`).
   - `.save(path)` / `.load(path)` for checkpoint persistence.
