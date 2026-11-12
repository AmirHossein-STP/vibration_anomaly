# 32. Phase 4: what others have done, which datasets exist, and which approach to take

Written 2026-10-29. This note is the evidence base for MASTER_PLAN Phase 4. The pre-registered
protocol is in notes/33.

**The owner's request.** Many public datasets have labelled healthy and faulty bearings under
many conditions. The target bearing has only healthy data, at some conditions. Detect its
faults and give their type under general conditions, with a model that learns a large part of
the problem itself from many bearings, plus "a little physics".

**Not this.** Phase 3 Track A (notes/29) learned a small correction on top of max-z. That is not
what was meant.

**Method of this review.** Three literature and catalogue searches (2026-10-29), each reading
25–110 sources: arXiv full texts, PMC/open-access papers, abstracts, and dataset landing pages.
Marks used below:
- **[v]**: read in full or in the relevant section;
- **[a]**: abstract or search snippet only;
- **[?]**: could not be verified.

Many IEEE, Elsevier and MSSP papers are paywalled, and their numbers are [a] or [?].

## 1. What the problem is called
No single standard name exists. It combines:

| part | standard name |
|---|---|
| learn on many labelled source bearings, work on a new one | **multi-source domain generalization** (cross-machine fault diagnosis) |
| the target has data, but only healthy data | **partial domain adaptation**, extreme case (target label set = {healthy}); bearing papers: "zero-fault-shot", "healthy-only target" |
| healthy data only at some conditions, use at others | **domain generalization across operating conditions** |
| detect, then type | **anomaly detection with a normal reference** + **transfer fault diagnosis** |
| the model reads the target's healthy data as input | **reference-conditioned (in-context) meta-learning** |

The closest public benchmark is in machine sound: **DCASE Task 2, "first-shot" anomalous sound
detection**. It has unseen machine types, normal-only training and a source/target domain shift.

## 2. Literature

### 2.1 Honest cross-machine numbers for learned models are low

| source | protocol | result |
|---|---|---|
| Abburi et al., PHM 2023, [arXiv 2309.17001](https://arxiv.org/abs/2309.17001) [v] | random split vs split by bearing | CWRU 85.8 → 69.5%; XJTU macro-F1 0.78 → 0.31 |
| Hendriks, Dumond, Knox, MSSP 169:108732 (2022) [a, via arXiv 2407.14625] | split by load (same bearings) vs by fault size | 95% vs **53%**; the single healthy CWRU bearing cannot be split without leakage |
| Vieira, Bauler, Rosa, Silva, MSSP 258:114640 (2026), [arXiv 2509.22267](https://arxiv.org/abs/2509.22267) [v] | splits by bearing, macro AUROC | CWRU: WDCNN 63–75% by input, envelope input best; RF on handcrafted 85%. PU: 55 ± 20% (time) to 79.6% (envelope). Ottawa ≈ 93%, cage 81 ± 14%. **Number of distinct training bearings is decisive.** Also: 40 of 41 CWRU papers used leakage-prone splits |
| YOTOnet, Wang et al., [arXiv 2605.04528](https://arxiv.org/html/2605.04528) (2026 preprint) [v] | **leave-one-dataset-out**, CWRU/MFPT/XJTU/Ottawa/HUST, IR vs OR only | mean F1 0.53 (1 source) → 0.705 (4 sources). Held-out CWRU 0.30–0.36, HUST 0.58–0.64, XJTU ≈ 0.74, Ottawa 0.91, MFPT 0.99. DANN, CORAL and MixStyle lower |
| Zhao et al., UDTL survey and benchmark, IEEE TIM 2021, [arXiv 1912.12528](https://arxiv.org/abs/1912.12528) [v] | cross-condition *within* each dataset; random 80/20 by window | CWRU, JNU > 95%; PU, PHM2009 ≈ 60%. Artificial → real PU damage: **negative transfer for every method**. AdaBN small gains. Recommends last-epoch reporting |
| Smith & Randall, MSSP 64–65 (2015) [a] | expert envelope analysis of every CWRU record | several CWRU records (several ball faults, 198–200) cannot be diagnosed by anyone: a ceiling on CWRU "ground truth" |
| Polito thesis, [webthesis 41189](https://webthesis.biblio.polito.it/41189/1/tesi.pdf) [a] | pooled CV vs held-out bearing | macro-F1 0.998 → 0.57 |

Reading:
- Our CWRU→PU collapse (notes/12) is typical, not an anomaly.
- Most "domain generalization" papers only cross load conditions inside one dataset (CWRU loads,
  PU conditions, JNU speeds), where the same bearings appear on both sides. Those numbers say
  nothing about a new machine. Examples:
  - Yan et al., Sensors 2025 [v]: CWRU ERM 94.95%, but 60–71% on their own gearbox;
  - MGADA 2025 [v]: ERM 98.14, GroupDRO 98.15, **IRM 16.6**;
  - FARNet 2025 [v]: within-machine only.

### 2.2 Approaches with real evidence of transfer across machines

**(a) Inputs aligned to fault frequencies.** This is the strongest family, and the same design
principle as our physics features.
- **SES-CNN**, Zhai et al., Sensors 24:3500 (2024),
  [PMC11175326](https://pmc.ncbi.nlm.nih.gov/articles/PMC11175326/) [v].
  - Input: kurtogram band → envelope spectrum → 21 peaks within ±1.5% of the OR/IR/ball
    harmonics and sidebands → fixed positions, max-normalised.
  - Across bearing types and speeds, with no target data:

    | task | SES | STFT | CWT | CSC |
    |---|---|---|---|---|
    | B→A1 | **94.0%** | 34% | 35% | 34% |
    | B→C | **90.0%** | 34% | 33% | 33% |
    | A+C→B | **87.0%** | 26% | 25% | 31.5% |

  - Caveat: 3 datasets, one of them their own; A+C→B was run once.
- **Zero-fault-shot**, Matania, Cohen, Bechhoefer, Bortman, MSSP 224:112117 (2025),
  [BGU](https://cris.bgu.ac.il/en/publications/zero-fault-shot-learning-for-bearing-spall-type-classification-by/) [a].
  Physics algorithms map signals into an invariant feature space, and a small network trained on
  **simulation only** classifies spall type. **≥ 98% on 6 datasets, vs ≤ 60% for prior state of
  the art.** This is the closest published match to our setting. PHM 2023 hypothesis-testing
  version: [phmconf 3489](https://papers.phmsociety.org/index.php/phmconf/article/view/3489).
- **Kiakojouri & Wang**, Sensors 25:2378 (2025),
  [PMC12030810](https://pmc.ncbi.nlm.nih.gov/articles/PMC12030810/) [v].
  - A 1-D CNN on 34 features: fault-harmonic and sideband amplitudes, simulated over
    137 catalogue bearings.
  - Simulation only → CWRU DE 88.4% (OR 94, IR 89, **ball 75**); 95.7% on diagnosable records.
- **Sobie, Freitas, Nicolai**, MSSP 99:403 (2018), doi 10.1016/j.ymssp.2017.06.025 [a]. Training
  data generated by simulation with angle-synchronous processing. It beat classifiers trained on
  other machines' real data, and caught a wind-turbine fault more than a month early.
- **Order tracking + 1-D CNN**, Sensors 2021,
  [PMC7863739](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7863739/) [v]. Unseen speeds:
  +11 points on their own data, +0.5 on CWRU.

**(b) Comparing against the unit's own healthy reference, learned.**
- **BearLLM**, Peng et al., AAAI 2025, [arXiv 2408.11281](https://arxiv.org/html/2408.11281v2) [v].
  - Input channels: query spectrum, fault-free reference from the same unit and condition, and
    their residual.
  - Trained on 9 datasets (CWRU, DIRG, HIT, IMS, JNU, JUST, MFPT, PU, XJTU), 262 conditions,
    10 classes.
  - Whole datasets held out: IMS 98.5%, JUST 90.2%, CWRU ≈ 90%. Removing the residual lowers
    JUST 90.2 → 87.5%.
  - Caveats: in-distribution splits are a random 7:2:1 (leak risk), and the reference comes from
    the *same condition*, which a target at an unseen condition does not have.
  - Code: [SIA-IDE/BearLLM](https://github.com/SIA-IDE/BearLLM).
- **Generalist image anomaly detection.** All score a query of a *never-seen class* against a
  few normal references. They are trained on many other classes with **real anomalies**.
  Residual (or registration) features vary far less between classes than raw features.

  | model | source | result | code |
  |---|---|---|---|
  | InCTRL | CVPR 2024, [arXiv 2403.06495](https://arxiv.org/html/2403.06495v3) [v] | up to +11.3 AUROC at 2 shots | — |
  | ResAD | NeurIPS 2024, [arXiv 2410.20047](https://arxiv.org/html/2410.20047v1) [v] | 4-shot AUROC 83.0 vs 81.5 InCTRL/WinCLIP, 75.4 RegAD; adding residuals rescues UniAD on new classes | [xcyao00/ResAD](https://github.com/xcyao00/ResAD) |
  | RegAD | ECCV 2022, [arXiv 2207.07361](https://arxiv.org/pdf/2207.07361) [a] | — | — |
  | MetaUAS | NeurIPS 2024, [arXiv 2505.09265](https://arxiv.org/pdf/2505.09265) [a] | trained on synthetic pairs only | — |

**(c) Synthesising faults on the target's own healthy data.** This is the only family designed
for a healthy-only target.
- **FaultPaste / Health Data Map**, Ha & Fink, MSSP 202:110680 (2023),
  [arXiv 2305.19569](https://arxiv.org/abs/2305.19569) [a]. Source fault signatures pasted onto
  target healthy data; planetary gearbox, extreme shift.
- **Op-GAN blind domain transition**, Kiranyaz et al.,
  [arXiv 2212.06154](https://arxiv.org/abs/2212.06154) [a]. Learns healthy→faulty on source
  machines and synthesises target faults. Detection recall ≈ 89% and 95% on two new motors.
- **Expert-knowledge augmentation**, Wang, Taal, Fink, IEEE TIM 2022,
  [arXiv 2107.01849](https://arxiv.org/abs/2107.01849) [a]. CWRU plus a wind turbine.
- **Simulation + adversarial augmentation**, Kim & Lee, PHM-AP 2023,
  [phmap 3778](https://www.papers.phmsociety.org/index.php/phmap/article/view/3778) [a]. No
  numbers given.
- Our own WP6 rejected synthetic faults *as a sensitivity estimate* (notes/21). As *training
  data* they are untested here.

### 2.3 Pretraining and foundation models

| work | data | held out? | result | relevance |
|---|---|---|---|---|
| **VibFM**, Mannone, Fischer, Dazer, PHME 2026, [paper](https://papers.phmsociety.org/index.php/phme/article/view/4912) [v] | masked-autoencoder ViT on log-STFT, 16 datasets (10 bearing, 6 gearbox), ≈ 400 h | **Paderborn held out**, bearing-level splits | 3-class: 48.9% scratch / 75.1% frozen / 85.5% fine-tuned. Healthy-only detection AUC 0.893 pooled, 0.865 per condition, **healthy scores drift with speed/torque/force around one threshold**. The authors name missing speed/load conditioning | Same failure as our Track B (notes/31). Code [SFZ-Uni-Stuttgart/VibFM](https://github.com/SFZ-Uni-Stuttgart/VibFM); weights on request |
| UniFault, [arXiv 2504.01373](https://arxiv.org/html/2504.01373v1) [v] | contrastive, 10 bearing sets, 9 B points | **no** (test sets in the pretraining pool) | few-shot 77–83%, +1–5 over TS2Vec | weak evidence |
| RmGPT, [arXiv 2409.17604](https://arxiv.org/html/2409.17604v2) [v] | generative, 5–7 sets | no | 99% in-domain; CWRU one-shot 82.5% | no held-out test |
| FD-LLM, [arXiv 2412.01218](https://arxiv.org/html/2412.01218v1) [v] | LLM on FFT-as-text, CWRU only | across loads / sensor positions | 94–99.8% across loads; **43–53% across sensor positions** | load transfer within CWRU is easy, everything else breaks |
| FreqCondNorm, [arXiv 2609.20535](https://arxiv.org/abs/2609.20535) [a] | leave-one-dataset-out pretraining | yes | MFPT 82.1% zero-shot; CWRU 24.7%, UOC 9.9% [?] | — |
| PHM-Vibench, [PHM-AP](https://papers.phmsociety.org/index.php/phmap/article/view/4303) [a] | benchmark framework for more than 20 vibration sets | — | — | loader and protocol scaffold, [GitHub](https://github.com/PHMbench) |

In-context and amortised anomaly detectors:
- **FoMo-0D**, ICML 2025, [arXiv 2409.05672](https://arxiv.org/html/2409.05672v4) [v]: a PFN
  trained on synthetic data. Statistically tied with kNN on 57 ADBench sets.
- **TimeRCD**, [arXiv 2509.21190](https://arxiv.org/html/2509.21190v3) [v]: synthetic-anomaly
  pretraining, no vibration data.
- **DADA**, ICLR 2025 [a].

Lesson: such detectors help only when the training prior matches the target physics. For us,
that means real source faults and real speed/load shifts.

### 2.4 DCASE Task 2, the closest benchmark
Setting, from the 2025 overview, [arXiv 2506.10097](https://arxiv.org/html/2506.10097v2) [v]:
- unseen machine types;
- normal-only training: 990 source + **10 target-domain clips** per machine;
- one threshold for both domains;
- harmonic mean of AUC and pAUC at FPR ≤ 0.1.

Winners score only 61–71 harmonic mean (2022–2025), so the problem is not solved there either.

**What wins:**
- Fine-tune a pretrained encoder (BEATs/EAT, LoRA or full) with **auxiliary angular-margin
  classification** (ArcFace over machine × attribute; pseudo-labels by clustering where
  attributes are missing).
- Score with **cosine 1-NN against the unit's own normal bank**.
- Use **per-domain score normalisation** and an ensemble of z-normalised scores. Example: AITHU
  2024, [report](https://dcase.community/documents/challenge2024/technical_reports/DCASE2024_Lv_110_t2.pdf) [v].

**Supporting results:**
- **ASDKit**, [arXiv 2507.10264](https://arxiv.org/pdf/2507.10264) [v], DCASE 2020–24, 4 seeds:

  | approach | score |
  |---|---|
  | frozen BEATs + kNN | 61.4 |
  | fine-tuned BEATs + kNN | 70.8 |
  | fine-tuned EAT + kNN | 71.1 |
  | CNN from scratch | 69.0 |

  Fine-tuning with auxiliary classification is worth about 10 points over frozen generic
  embeddings. That is our MOMENT result (notes/31), seen in a second field.
- **FeatEx**, [arXiv 2312.09578](https://arxiv.org/html/2312.09578v1) [v]: adding a
  self-supervised loss *on top of* auxiliary classification raised DCASE2023 eval AUC from 67.9
  to 72.6. SSL alone was worse.
- **GenRep**, [arXiv 2409.05035](https://arxiv.org/html/2409.05035) [v]: frozen BEATs, separate
  source and target banks, MemMixup and domain z-normalisation scored 73.8.
- **Local-density score normalisation**, [arXiv 2509.10951](https://arxiv.org/abs/2509.10951)
  [a]; code [merlresearch](https://github.com/merlresearch/anomaly-score-normalization).
- **Scoring-backend study**, [arXiv 2606.19269](https://arxiv.org/abs/2606.19269) [a]: the choice
  of scoring backend changes target AUC by 13.8 points on average, pooling only by 3.2.
- **Domain-shift review**, [arXiv 2503.10435](https://arxiv.org/html/2503.10435v3) [v]: no single
  fix is enough; combine them.

**Where DCASE differs from us:** it gives about 10 normal clips at the *shifted* condition. Every
domain fix depends on them. With no healthy data at the new condition, only conditioning on
speed/load and training on cross-condition episodes address the shift.

### 2.5 Approaches that do not fit, or lack evidence
- **Domain adaptation needing unlabelled target faults.** Out by constraint #1.
  - Zhu, Chen, Shen, IEEE TII 17(7) 2021, multi-source adversarial alignment [a].
  - Partial and open-set domain adaptation (Li et al. 2020; Wang, Michau, Fink 2020
    [arXiv 2001.02015](https://arxiv.org/abs/2001.02015); Zhao & Shen RESS 2022): all assume
    some unlabelled faulty target samples. **None was tested with a strictly healthy-only
    target.**
- **Cross-machine domain generalization papers with paywalled numbers** [a/?]: Whitening-Net
  (TNNLS 2022), DCFN (MSSP 2023), PhysiCausalNet (TII 2024), RFACGN (MSSP 2023), and the
  Zhao/Zio/Shen RESS 2024 DG benchmark
  ([code](https://github.com/CHAOZHAO-1/Domain-generalization-fault-diagnosis-benchmark): its
  cross-machine protocol is CWRU+IMS+JNU → HUST).
- **IRM:** unstable (16.6% on CWRU in MGADA).
- **AdaBN:** small gains in UDTL. It re-centres on healthy statistics, which is a learned
  version of our baseline normalisation.
- **TENT-style test-time adaptation:** no rigorous bearing result found.
- **LLM front-ends** (FD-LLM, RmGPT, KG-SR-LLM): no evidence across machines, and text adds
  nothing to detection.
- **Learnable front-ends** (WaveletKernelNet, SincNet): within-dataset gains only.
- **Cyclic spectral coherence images:** transferred no better than STFT in Zhai's comparison.

### 2.6 Gaps
- **No public leave-one-dataset-out benchmark** scores detection plus typing with a healthy-only
  target. Our protocol (notes/33) is itself a contribution.
- **Cage and ball are the weak classes everywhere:** CWRU ball 75%, Ottawa cage AUROC 0.81 ± 0.14.

## 3. Options compared

| # | option | evidence across machines | fit to a healthy-only target | cost | verdict |
|---|---|---|---|---|---|
| O1 | supervised DG on spectrogram/raw input (ERM, DANN across sources, MixStyle) | weak; near chance in honest tests; notes/12 | healthy data only sets the threshold | low | **control only** |
| O2 | model on **fault-order-aligned** input trained on many sources, with detect and type heads | strong (§2.2a) | good; needs geometry, falls back to the geometry-free view | low–med | **core: M1** |
| O3 | DCASE recipe: encoder trained with auxiliary angular-margin classification, 1-NN to the unit's own healthy bank, per-condition score normalisation | strong in machine sound; untested on vibration | native | med | **core: M1's detection head** |
| O4 | **reference-conditioned residual model**, trained in episodes with references from a *different condition* than the query; outputs anomaly + type | good (§2.2b) | native; "learns the problem" | med–high | **core: M2** |
| O5 | multi-dataset self-supervised pretraining (VibFM-style masked autoencoder) as initialisation | moderate; helps classification, not the threshold | neutral | high | **conditional** |
| O6 | synthetic faults injected into target healthy data | moderate, per paper | native | low | **augmentation + per-unit calibration** |
| O7 | AdaBN on target healthy data | weak | native | trivial | **ablation** |
| O8 | LLMs; in-context tabular/time-series anomaly models; frozen generic time-series foundation models | none or ties kNN; MOMENT closed (notes/31) | — | — | **rejected** |

## 4. Datasets

The canonical community list is
[VictorBauler/awesome-bearing-dataset](https://github.com/VictorBauler/awesome-bearing-dataset)
(93 entries). About 30 primary pages were checked against it. The box cannot reach Kaggle, Google
Drive/GCS, KAt (uni-paderborn.de) or CWRU's site (remote/README.md). **HUST in this repo is the
Hanoi set** (Mendeley cbv7jyx4p9, 6204–6208), not HUST-Huazhong.

### 4.1 In use (Tier 0)
CWRU, Paderborn KAt, Ottawa 2018, Ottawa 2023 (UORED), MFPT, HUST-Hanoi, XJTU-SY, Paderborn LDM,
IMS, FEMTO. Known issues:
- **CWRU:** one healthy bearing; bearing-split accuracy falls sharply. The SEU GitHub repo and
  an IEEE DataPort "OOD" set contain CWRU copies.
- **Ottawa 2023:** load is confounded with the ball class, and manufacturer with the IR class.

### 4.2 Sealed (never in training)
- `ferrara` and `kaist_rtf` are pinned (notes/28).
- Also excluded from training as the same labs:
  - Ferrara outer-ring EDM set (Mendeley 8wdzm5gwng);
  - every KAIST-group set: varying load ztmf3m7h5x, varying speed vxkj334rzv / x3vhp8t6hg /
    j8d8pfkvj2, NOVIC+ Zenodo 15742617 / 15743008 / 15743373.
- KIMM (Zenodo 19550318) is a different institute.

### 4.3 Tier 1: acquire first
All are directly downloadable from the box's reachable hosts and add real diversity.

| registry name | source | rig / bearing | physical bearings | faults | conditions | fs | size | licence | notes |
|---|---|---|---|---|---|---|---|---|---|
| `dirg` | Zenodo 3559553 | Politecnico di Torino high-speed spindle; roller bearings B1/B3; geometry in Daga et al., MSSP 2019 | ≈ 7 states + 1 endurance | IR and roller indentations 150/250/450 µm (artificial); 230 h endurance | 0–500 Hz shaft (≤ 30k rpm) × 0/1000/1400/1800 N | 51.2 kHz grid / 102.4 kHz endurance [?] | 3.2 GB | CC BY 4.0 | no OR; same bearing remounted across conditions → split by bearing |
| `unsw` | Mendeley h4df4mgrfb v3 (HF mirror alidi/bearing-run2failure-unsw) | UNSW rig, 10.5 kN radial; model [?] | 4 tests | OR spall **grows naturally** from a seeded defect | 6 Hz continuous; snapshots 6/12/15/20 Hz | 51.2 kHz; 2 encoders 1024/rev | [?] | CC BY 4.0 | real damage growth, encoder |
| `saarland` | Zenodo 15376389 (CSV) / 11108502 (MATLAB) | NU206-E-XL-TVP2 cylindrical roller | [?] | artificial IR | 85–969 rpm, 0–3300 N, **mounting position varied** | 20 kHz, 60 s | 1151 recordings | CC BY 4.0 | built for domain-shift work with group CV |
| `uos` ×3 | Mendeley 53vtnjy6c6, 7trwzz77xh, 2cygy6y4rk | Univ. of Seoul; **6204 deep-groove, N(J)204 cylindrical roller, 30204 tapered** | [?] | IR/OR/ball + compound with misalignment, unbalance, looseness (artificial) | 600–1600 rpm (6 speeds) | 8 kHz / 16 kHz | ≈ 384 files per subset | CC BY 4.0 | low fs; bearing type changes on one rig |
| `dlr` | Mendeley chwhh9n3bf v1 | FAG QJ212TVP four-point contact (aerospace) | [?] | EDM spalls, 3 sizes, IR and OR + healthy | 60/500 rpm; axial 5/8.8 kN | 25.6 kHz | 28 × 30 s | [?] | large bearing, low speed |
| `mafaulda` | UFRJ www02.smt.ufrj.br/~offshore/mfs | SpectraQuest ABVT; 8 balls, BPFO 2.998, BPFI 5.002 | healthy + 3 defective, 2 positions | cage, OR, ball (artificial, from the rig maker) | 737–3686 rpm in ≈ 60 rpm steps; masses | 50 kHz, 5 s | 13 GB, 1951 files | none stated | **fault class = one bearing** (confound); naming inconsistent |
| `sdust` | GitHub JRWang-SDUST/SDUST-Dataset | 6205 | [?] | IR/OR/ball 0.2/0.4/0.6 mm | 6 speeds 1000–3000 rpm + 3 time-varying ranges + 4 loads | 25.6 kHz, 40 s | [?] | none | one unlisted 1797 rpm file |
| `sqv` | GitHub shenliuuu/SQ-dataset-with-variable-speed-for-fault-diagnosis | NSK 6203 (SpectraQuest) | 7 states | IR/OR × 3 severities (machined) | run-up to 3000 rpm, hold, run-down; speed pulse | 25.6 kHz | 6–10 runs per class | none | — |
| `hust_hz` | GitHub CHAOZHAO-1/HUSTbearing-dataset | SpectraQuest, ER-16K | 9 | IR/OR/ball/combined × 2 severities | 10 speeds 20–80 Hz + 0–40–0 Hz ramp | 25.6 kHz, ≈ 10 s | 99 xlsx | none | ER-16K rig family as Ottawa 2018; files may live on Google Drive or Quark → check from the box |
| `jnu` | GitHub ClarkGableWang/JNU-Bearing-Dataset | N205/NU205 [?] | 4 | wire-cut IR/OR/roller | 600/800/1000 rpm | 50 kHz | 12 CSV | none | paper does not match the files |
| `nln_emp` | 4TU doi 10.4121/2b61183e-c14f-4131-829b-cc4822c369d0 | real Navy e-motor pumps, 6309/6308 | several | milled race defects, roller damage, contaminated grease | 50/75/100% load, VFD | 20 kHz, 5 accelerometers + current | [?] | CC0 | real machines, seeded faults |
| `upm` ×3 | Zenodo 3898941, 5084404, 8241763 | FAG 22205E1KC3 spherical roller | several | rolling element / OR / IR / combined at 4 levels | 200/350/500 rpm, 1.4 kN | 40 kHz | small | CC BY 4.0 | a 4th record is restricted |
| `pla` | Mendeley yrms2v89p7 | Army Eng. Univ. PLA, NU205 | [?] | 5 bearing, 3 gear, 6 mixed | 1200/1800/2400 rpm + 200–2400–200 sweep | 16 kHz | [?] | CC BY 4.0 | — |

### 4.4 Tier 2: smaller, harder to obtain, or special
- **Unusual sensors:**
  - Mehran UET (Mendeley fm6xzxnf36), MEMS sensor, 10 kHz, CC BY;
  - HAUST-LDV (3d5kcz83ny), laser vibrometer, 6206, CC BY.
- **Very low speed:** CUMTB pitch bearing (2n9jkd384k, md6hnhpv3b; 408 mm, 1–3 rpm) and JUST
  slewing bearing (hwg8v5j8t6, rcxgmdxhbr; 2–12 rpm).
- **Ramps and varying speed:** VibroBox (fbf6y8m4mv and others; 96 kHz + tacho, ramps), MCC5-THU
  (p92gj2732w; bearing faults only combined with gear faults), Army PLA sweep.
- **Other rigs:** Arkansas (figshare 22693120; 6.4 kHz, 15 GB), UESTC (GitHub; UCPH20),
  HIT-SM (GitHub hitwzc; same faults on two rigs, a natural cross-rig test), SEU (GitHub
  cathysiyu; **dedupe its CWRU copies**).
- **Positives only:** Adelaide (figshare; EDM OR, no healthy).
- **Google Drive only (box can't reach it):** HIT inter-shaft aero-engine (GitHub HouLeiHIT;
  28 LP/HP speed pairs, casing + displacement sensors). It needs a Mac download and
  `remote/box data push`, with owner approval.
- **Restricted:** ISED Politecnico di Torino (Zenodo 13913253, 14856937; SKF 22240, 127–997 rpm)
  needs a signed agreement. Worth requesting for a very large bearing.

### 4.5 Field-realism test (never trained on)

| dataset | source | content | licence |
|---|---|---|---|
| SCA | Mendeley tdn96mkkpt v2 | pulp mill 2019–22, 10 real bearing-fault cases, speed and fault frequencies | CC BY 4.0 |
| Wind turbine HSS bearing | GitHub mathworks/WindTurbineHighSpeedBearingPrognosis-Data | 2 MW turbine, real IR fault over 50 days, 97.6 kHz, 6 s per day | CC BY-NC-SA 4.0 |

### 4.6 Skipped
- **Kaggle-only:** NEEPU, SUBF, HSE Similar System, Selçuk.
- **Baidu-only:** HDU PT500.
- **Do not exist as public downloads:** CQU, SMU, KAMP bearing, QPZZ-II (no files), an XJTU gear
  set.
- **Not useful:** UoC/UConn (gears only); VBL-VA001 (each class on a different pump), KIMM
  (class = balls removed), Lenze-MB (drive signals only).
- **Not checked:** Luleå wind (SND; access terms), NREL GRC, PHM 2009, BJTU-RAO (IEEE account).

### 4.7 Rig redundancy and splitting
- **One rig family.** SpectraQuest rigs and ER-16K/12K/10K bearings are shared by Ottawa 2018,
  HUST-Huazhong, MAFAULDA, SQV, SEU, HIT-SM, VIT Vellore, SUSU, Tecnalia and HUST transmission.
  They add volume, not domain diversity, so leave-one-lab-out keeps them in **one group**.
- **Fault class often = one physical bearing or motor** (MAFAULDA, JNU, VBL, KIMM). Split by
  bearing, motor and session, never by window. Report the **effective number of bearings** per
  class.

## 5. What this means for Phase 4
- **Keep the physics in the input**, not in a hand-made score. Order-envelope spectra, plus a
  view aligned to the bearing's fault orders, are the representation every cross-machine success
  shares.
- **Learn the rest from many bearings:**
  - **M1:** a multi-source model with an auxiliary-classification embedding and kNN to the
    unit's own healthy bank (DCASE);
  - **M2:** a reference-conditioned residual model trained on cross-condition episodes
    (BearLLM/ResAD, fixed for the condition gap).
- **Treat speed and load as inputs and as a training axis.** That is the piece VibFM, Track B and
  DCASE all point to.
- **Measure the false-alarm rate on a threshold set from target healthy data only,** at
  conditions the reference did not cover. Ranking AUC alone hides the failure (notes/31).
