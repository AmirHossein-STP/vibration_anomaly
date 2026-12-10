# 40. WP31: does bandwidth (sample rate) and the demodulation band limit detection?

**Pre-registration, written 2026-11-12, before any WP31 code was run on data.**

**Why.** The sets weak even with a same-condition reference (JNU 0.67, DIRG 0.68, MAFAULDA
0.65, Saarland 0.77) were all recorded at 20–51 kHz, and the bank cut them to 12 kHz. Bearing
impacts excite structural resonances that are often above 6 kHz. v1.1 also demodulates one
whitened full band. The owner can choose the sensor rate, so the answer is a sensor
recommendation.

## WP31a: head-room audit (diagnostic only; it chooses nothing)
**Question.** Do the 12 kHz v1.1.1 z-features separate fault from healthy at all, or is the
max-z aggregation the bottleneck?

**Method.** Per set, on the SC folds of notes/34:
- each test window's z (135 bins, against its condition's first-half reference) is a feature
  vector;
- a logistic regression (L2, C = 1, class-balanced) is trained **leave-one-condition-out
  within the set**: positives are faults, negatives the second-half healthy windows;
- its AUC on the held-out condition is compared with max z's AUC on the same windows.

**Reading.**
- Oracle ≫ max z (by more than 0.05): the information is in the 12 kHz features and the
  aggregation loses it.
- Both low: the features, i.e. the band or the rate, are the limit.

It uses labels of the **source sets themselves**. It never feeds a target decision.

## WP31b: native-rate bank
- Registry `*_hr` entries (jnu, dlr, dirg, sqv, upm_a/b/c, mafaulda, sdust, saarland): the
  same sources and condensers with `--fs-out native`, format p4bank-2, each record at its own
  rate.
- Originals at native rate through their existing loaders: HUST (51.2 kHz, `pdx.hust`) and
  Ottawa 2018 (200 kHz, `pdx.ottawa2018`, encoder phase).
- **Not in WP31:**
  - UOS and PLA: 16 kHz native, no native copy;
  - CWRU and PU: their high-rate copies need new loaders;
  - DLR, UPM c, MFPT: single condition, SC only. DLR and UPM c are kept for SC.

## WP31c: arms
**Rate.** The rate cap ρ ∈ {12, 25.6, 51.2} kHz. A record is resampled (polyphase, as
`bank.to_bank_rate`) to min(native, ρ). The rate each set actually used is reported.

**Bands.** Each band is read as v1.1.1 reads its one band: CPW-whitened, then band-pass
(4th-order Butterworth, zero phase), then squared Hilbert envelope, then envelope order
spectrum, then 135 geometry-free bins (`geofree2.read_bins_interp`).

| ρ | full arm | multi arm: full band plus |
|---|---|---|
| 12 kHz | whitened full band (= v1.1.1) | [0.5–2], [2–4], [4–5.8] kHz |
| 25.6 kHz | whitened full band | [0.5–2], [2–4], [4–6.5], [6.5–10] kHz |
| 51.2 kHz | whitened full band | the 25.6 kHz bands plus [10–16], [16–24] kHz |

A band whose upper edge is at or above the record's Nyquist frequency is left out for that
record.

**Windows.**
- Constant speed: 1 s windows with a 0.5 s hop, at the arm's rate.
- Measured varying speed (SQV, Ottawa 2018): 20-revolution order-tracked windows with a
  10-revolution hop, as `v2_cache.rows_of` does.

**Score.** The max z over (band × bin), skipping bins empty in the reference. The conformal
threshold (α = 0.10) is computed over the **same max** on cross-fitted reference scores, so
the extra comparisons of the multi arm are paid for in the threshold. The full arm at 12 kHz
is v1.1.1.

**Folds.** The same three designs per unit (notes/34 R; notes/38 R2):
- **SC:** reference = first halves at c; tests at c.
- **CG:** reference = first halves at R; tests at c ≠ R.
- **P2:** reference = first halves at R ∪ R2; tests at c ∉ {R, R2}.

Each fold part is capped at 3000 with its own rng(0).

**Parity.** For the sets also in notes/38, the 12 kHz full arm on the native bank is **not**
bit-identical to notes/38: the native bank resamples from the native rate once, while the
p4bank-1 cache did the same resampling at condense time. The difference must be ≤ 0.005 mean
AUC per set. A larger gap stops the run, for a check.

## Adoption (the sensor recommendation)
The smallest ρ whose **multi** arm meets all of:
1. mean SC AUC ≥ the 12 kHz full arm + 0.03;
2. no set's SC AUC lower than the 12 kHz full arm by more than 0.02;
3. mean P2 worst-unit FA ≤ the 12 kHz full arm + 0.02.

**Reported, not gated:**
- the multi-vs-full gap at each rate (band choice);
- CG numbers;
- which bands the alarms come from (the share of positives whose max is in each band).

**Reading.**
- **Some ρ passes:** the sensor spec is "sample at ≥ ρ, demodulate in fixed bands".
  v1.2's detector is the multi arm at ρ.
- **Nothing passes, but the oracle of WP31a ≫ max z:** the head-room is in aggregation.
  WP33's learned scorer is where to look.
- **Neither:** at these sets' fault sizes, detection is limited by the data, not by bandwidth.

---

## Preliminary Result (2026-12-10, 9/12 `*_hr` sets — runs `20261210-135629_wp31c-cache-9hr`, `20261210-174828_wp31-prelim3`)

Completed on the 9 non-Mendeley `*_hr` sets (`jnu`, `dirg`, `sqv`, `upm_a/b/c`, `mafaulda`, `sdust`, `saarland`); **pending** Mendeley sets (`dlr_hr`, `hust`, `ottawa_2018`). Full tables in `outputs/p5/wp31/{audit.md,report.md,summary.json}`.

- **WP31a (head-room audit, 10 sets):** mean oracle AUC **0.885** vs max-z AUC **0.836** (`+0.049` gap). Largest head-room on `jnu` (`+0.267`), `saarland` (`+0.108`), and `mafaulda` (`+0.081`); `dirg` has none at 12 kHz (`-0.004`).
- **WP31c parity:** PASS on all 9 sets (`12 kHz full` SC AUC within `±0.0016` of `notes/38` `v1.1.1`).
- **WP31c rate × band (9 sets):**
  - `full 12k` SC AUC `0.829` → `multi 25.6k` `0.877` → `multi 51.2k` `0.891` (strong gains on `jnu` `0.673→0.953`, `dirg` `0.676→0.885`, `mafaulda` `0.650→0.828`).
  - **Gate verdict (9/12 sets):** `Adopted rate: None` — `upm_a/b/c` drop at `51.2 kHz` (`upm_c` also `0.935→0.909` at `25.6 kHz`), and `sdust` P2 worst-unit FA rises from `0.000` (`12 kHz`) to `0.625` (`25.6/51.2 kHz multi`) / `0.900` (`full`).
