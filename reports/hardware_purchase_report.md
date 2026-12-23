# Hardware Purchase Report — Local Compute Replacement for `vibration_anomaly_detection`

**Date:** 2026-11-25  
**Target Budget:** ~500,000,000 Toman (flexible)  
**Baseline to Replace:** Rented GPU server ([remote/README.md](../remote/README.md))  
- **OS:** Ubuntu 22.04.5  
- **GPU:** NVIDIA RTX 3090 (24 GB VRAM, CUDA 12.8)  
- **CPU / RAM:** 8 cores / 29 GiB RAM  
- **Storage:** 32 GiB persistent vault (~9 GB datasets + ~20 GB outputs/caches) + 100 GB SSD  

---

## 1. Flexible Project Hardware Requirements

The repository runs two distinct types of workloads ([MASTER_PLAN.md](../MASTER_PLAN.md)):
1. **Physics & Signal-Processing Pipelines (`v1.1.1`, CPW+SES, FFT, CUSUM, `serving_core`):** CPU- and RAM-bound; benefits from high core count (8–28+ cores) and ≥ 32 GB RAM for multi-dataset sweeps across 18+ bearing datasets.
2. **Deep Learning & Foundation Models (PyTorch multi-seed training, `M1`/`M2`, `MOMENT-1`):** GPU-bound (NVIDIA CUDA 12.x); `MOMENT-1` and large batch sizes benefit from **16–24 GB VRAM**, while standard models run comfortably on **10–12 GB VRAM**.

| Component | Minimum (Physics + Light ML) | Recommended (Balanced R&D) | Full Server Parity (Heavy DL / `MOMENT-1`) |
|---|---|---|---|
| **GPU (NVIDIA CUDA)** | Optional / 6–8 GB | **10–12 GB VRAM** (RTX 3060 12GB / 3080 10GB / 4070 Super / 5070 12GB) | **24 GB VRAM** (RTX 3090) |
| **CPU** | 4–6 cores / 8–12 threads | **8–16+ cores** (Core i7 / Ryzen 7 / Xeon E5 v4) | **8–28+ cores** (Core i7 / Ryzen 9 / Xeon W or Dual Xeon) |
| **RAM** | 16 GB | **32 GB** | **32–64 GB** |
| **Storage** | 256 GB SSD | **512 GB – 1 TB SSD** | **1 TB NVMe SSD** (+ optional HDD) |
| **PSU** | 500–650 W | **750–850 W** (80+ Gold/Workstation) | **850–1125 W** (80+ Gold/Workstation) |
| **OS** | Ubuntu 22.04 / 24.04 LTS | Ubuntu 22.04 / 24.04 LTS | Ubuntu 22.04 / 24.04 LTS |

---

## 2. Market & Store Findings (2026-11-25)

Prices below were gathered directly from **stockland.ir** live product configurators and cross-checked with **torob.com**, **lioncomputer.com**, **stokala.com**, and **iranhpserver.com**:
- **stockland.ir** provides transparent, live 2026 component-level pricing for stock workstations (Dell Precision, HP Z-series), gaming/desktop towers (HP OMEN, ASUS Prime), and standalone GPUs.
- **torob.com** shows slightly lower street prices on standalone **used/stock RTX 3090 24 GB** (**320M–340M Toman** vs. 364.5M on `stockland.ir`) and live 2026 pricing on **RTX 4070 Super 12 GB** (**220M–320M Toman**) and current-gen Intel CPUs (**i5-14400: 34M–38M**, **i7-14700: 75M–86M**).
- *Note on stale listings:* Older cached pages on some workstation resellers (e.g. `iranhpserver.com` showing 24M–51M for T5820 or 39M–109M for Z840) reflect older pricing and do not match current 2026 market rates; always request a same-day invoice when buying outside `stockland.ir` or `torob.com`.

---

## 3. Complete Configured Options & Final Prices

Every option below is specified **end-to-end** (CPU, RAM, SSD, GPU, PSU) with **no hidden base-config gaps**.

### Option 1 — **Exact Server Parity (24 GB VRAM): Dell Precision T5820 + RTX 3090 24 GB**
*Best if you want 1:1 VRAM parity with the rented RTX 3090 box for `MOMENT-1` and heavy PyTorch workloads.*

| Part | Specification | Source | Price (Toman) |
|---|---|---|---|
| **Chassis / MB / PSU** | Dell Precision T5820 Tower (**950W PSU**) | `stockland.ir` | *(included in base)* |
| **CPU** | Intel Xeon W-2104 (4C / 4T — *recommend upgrading to W-2135/W-2145 if available*) | `stockland.ir` | *(included in base)* |
| **RAM** | 16 GB DDR4 ECC (base) + **16 GB DDR4 ECC upgrade → 32 GB** | `stockland.ir` | 120,800,000 (base incl. 256GB SSD + K620) + ~26,700,000 (RAM) |
| **Storage** | 256 GB SSD (base) → **upgrade to 1 TB SSD** | `stockland.ir` | + ~35,600,000 (net) |
| **GPU** | **NVIDIA GeForce RTX 3090 24 GB** (standalone) | `torob.com` / `stockland.ir` | **320,000,000 – 340,000,000** (`torob.com`) or **364,500,000** (`stockland.ir`) |
| **Final Configured Price** | *(with 32 GB RAM + 1 TB SSD + RTX 3090)* | | **~503M – 547M Toman** *(or ~441M–485M keeping 16 GB / 256 GB initially)* |

- **Pros:** Full **24 GB VRAM**; 950W Dell workstation PSU; ECC memory.
- **Cons:** Base Xeon W-2104 is only 4 cores (bottleneck for CPU-heavy `v1.1.1` sweeps unless upgraded to a 6–8+ core Xeon W-2135/2145); must verify physical GPU length and 8-pin PCIe power connectors in the T5820 chassis before purchase.

---

### Option 2 — **Best All-Around CPU + GPU Workstation: HP Z840 + RTX 3080 10 GB**
*Best single-vendor, zero-compatibility-risk workstation for running both CPU-heavy multi-dataset sweeps and fast CUDA deep learning.*

| Part | Specification | Source | Price (Toman) |
|---|---|---|---|
| **Base Workstation** | HP Z840 Tower (Dual-Socket, **1125W PSU**) | `stockland.ir` | 234,400,000 *(includes Dual CPU + 16GB + 500GB + basic GPU)* |
| **CPU** | **2× Intel Xeon E5-2680 v4 (28 cores / 56 threads)** | `stockland.ir` | *(included in base)* |
| **RAM** | 16 GB (base) + **16 GB DDR4 2400 ECC → 32 GB** | `stockland.ir` | + 26,700,000 |
| **Storage** | 500 GB SATA SSD (base) → **1 TB SSD** | `stockland.ir` | + 35,600,000 *(net: 56.4M − 20.8M)* |
| **GPU** | **NVIDIA GeForce RTX 3080 10 GB** (configurator) | `stockland.ir` | + 182,400,000 *(net: 193.4M − 11M)* |
| **Final Configured Price** | **Complete 28C/56T + 32 GB + 1 TB + RTX 3080** | `stockland.ir` | **479,100,000 Toman** |

- **Optional CPU Boost:** Upgrade to **2× Xeon E5-2697 v4 (36C / 72T)** for **+20,800,000 Toman** (Total: **499,900,000 Toman**).
- **Pros:** Massive **28–36 cores** for `v1.1.1` parallel feature extraction; 32 GB ECC RAM; 1 TB SSD; 1125W PSU; assembled and tested as a single unit.
- **Cons:** 10 GB VRAM (vs. 24 GB on RTX 3090) requires smaller batch sizes or `fp16` on `MOMENT-1`; older PCIe 3.0 / DDR4 platform.

---

### Option 3 — **Modern High-Speed Build (Custom / Pre-built): Core i7-14700 + RTX 4070 Super / 5070 12 GB**
*Best if you prefer modern DDR5 + PCIe 4.0/5.0 hardware with warranty (via `stockland.ir` HP OMEN 45L or custom assembly from `lioncomputer.com` / `torob.com`).*

| Part | Specification | Source | Price (Toman) |
|---|---|---|---|
| **Base Platform** | HP OMEN 45L GT22 (DDR5, Liquid/High-Airflow, High-Wattage PSU) | `stockland.ir` | 317,900,000 *(base w/ i7-12700, 16GB DDR5, 512GB NVMe)* |
| **CPU Upgrade** | **Intel Core i7-14700 (20C / 28T)** | `stockland.ir` | + 21,800,000 *(net: 98M − 76.2M)* |
| **RAM** | 16 GB DDR5 (base) → **32 GB DDR5** | Market / `stockland.ir` | + ~40,000,000 – 50,000,000 |
| **Storage** | 512 GB NVMe (base) → **1 TB NVMe** | `stockland.ir` | + 16,300,000 *(net: 38.1M − 21.8M)* |
| **GPU** | **RTX 5070 12 GB** (`stockland.ir`: 266.6M) *or* **RTX 4070 Super 12 GB** (`torob.com`: 220M–270M) | `stockland.ir` / `torob.com` | **220,000,000 – 266,600,000** |
| **Final Configured Price** | *(above 500M on OMEN 45L; ~470M–530M if custom-built on B760)* | | **~616M – 672M Toman** *(OMEN 45L)* / **~480M – 540M** *(custom B760 + 4070 Super)* |

- **Pros:** Very fast single-core & multi-core speed; DDR5; modern Tensor cores (Ada/Blackwell); lower GPU power draw (~220–250W) and cooler/quieter operation.
- **Cons:** 12 GB VRAM; exceeds 500M Toman unless built with a B760 motherboard + i5-14400/i7-14700 + RTX 4070 Super 12 GB from `torob.com`/`lioncomputer.com`.

---

### Option 4 — **Best Value / Under-Budget Workstation: HP Z440 + RTX 3060 12 GB**
*Covers 95% of project workloads at ~55% of the budget.*

| Part | Specification | Source | Price (Toman) |
|---|---|---|---|
| **Base Workstation** | HP Z440 Tower (**700W PSU**) | `stockland.ir` | 84,300,000 *(includes E5-2680 v4, 16GB, 500GB, basic GPU)* |
| **CPU** | **Intel Xeon E5-2680 v4 (14 cores / 28 threads)** | `stockland.ir` | *(included in base)* |
| **RAM** | 16 GB (base) + **16 GB DDR4 2400 ECC → 32 GB** | `stockland.ir` | + 32,700,000 |
| **Storage** | 500 GB SATA SSD (base) → **1 TB SSD** | `stockland.ir` | + 35,600,000 *(net: 56.4M − 20.8M)* |
| **GPU** | **NVIDIA GeForce RTX 3060 12 GB** (configurator) | `stockland.ir` | + 125,500,000 *(net: 136.5M − 11M)* |
| **Final Configured Price** | **Complete 14C/28T + 32 GB + 1 TB + RTX 3060 12 GB** | `stockland.ir` | **278,100,000 Toman** |

- **Pros:** **12 GB VRAM** (more VRAM than RTX 3080 10 GB), 14 cores / 28 threads, 32 GB ECC RAM, 1 TB SSD, ~220M Toman under budget.
- **Cons:** RTX 3060 is ~2–2.5× slower in raw FP16/FP32 compute than RTX 3080/3090; 700W PSU limits future 350W GPU upgrades.

---

### Option 5 — **Mid-Budget Modern Desktop: ASUS Prime Eco (i5-14400) + RTX 3060 12 GB**
*Clean, newer DDR5 desktop for home/office use under 400M Toman.*

| Part | Specification | Source | Price (Toman) |
|---|---|---|---|
| **Base Desktop** | ASUS Prime Eco (ASUS H610 DDR5, **750W PSU**) | `stockland.ir` | 199,800,000 *(includes i5-12400, 16GB DDR5)* |
| **CPU Upgrade** | **Intel Core i5-14400 (10C / 16T)** | `stockland.ir` | + 3,200,000 *(net: 54.3M − 51.1M)* |
| **RAM** | 16 GB DDR5 (base) → **32 GB DDR5** | Market | + ~40,000,000 |
| **Storage** | **1 TB NVMe SSD** | `stockland.ir` | + 56,400,000 |
| **GPU** | **NVIDIA GeForce RTX 3060 12 GB** | `stockland.ir` | + 132,000,000 |
| **Final Configured Price** | **Complete i5-14400 + 32 GB DDR5 + 1 TB NVMe + RTX 3060 12 GB** | `stockland.ir` | **~431,400,000 Toman** *(~391M with 16 GB)* |

---

## 4. Side-by-Side Comparison

| Option | Final Price (Toman) | CPU | RAM | Storage | GPU (VRAM) | `v1.1.1` (CPU) | DL Training | `MOMENT-1` (24 GB) |
|---|---|---|---|---|---|---|---|---|
| **1. Dell T5820 + RTX 3090** | **~503M – 547M** | Xeon W-2104 (4C) | 32 GB ECC | 1 TB SSD | **RTX 3090 (24 GB)** | Good *(upgrade CPU ideal)* | **Excellent** | **Full Parity** |
| **2. HP Z840 + RTX 3080** | **479.1M** *(499.9M w/ 36C)* | **2× E5-2680 v4 (28C)** | 32 GB ECC | 1 TB SSD | **RTX 3080 (10 GB)** | **Excellent** | **Very Good** | Needs `fp16`/small batch |
| **3. Custom/OMEN + 4070S/5070** | **~480M – 672M** | i7-14700 (20C) | 32 GB DDR5 | 1 TB NVMe | **4070S / 5070 (12 GB)** | **Excellent** | **Very Good** | Needs `fp16`/small batch |
| **4. HP Z440 + RTX 3060 12GB** | **278.1M** | E5-2680 v4 (14C) | 32 GB ECC | 1 TB SSD | **RTX 3060 (12 GB)** | **Very Good** | Good | Needs `fp16`/small batch |
| **5. ASUS Prime + RTX 3060 12GB** | **~431.4M** | i5-14400 (10C) | 32 GB DDR5 | 1 TB NVMe | **RTX 3060 (12 GB)** | **Very Good** | Good | Needs `fp16`/small batch |

---

## 5. Final Recommendation & Pre-Purchase Checklist

1. **Best Overall Pick (~479M Toman):** **Option 2 (HP Z840 + RTX 3080 10 GB + 32 GB ECC + 1 TB SSD)**. It stays under 500M Toman, comes as one pre-tested workstation with a 1125W PSU, and gives you 28 cores / 56 threads for fast physics/signal sweeps plus a strong CUDA GPU.
2. **Best If 24 GB VRAM Is Non-Negotiable (~503M–547M Toman):** **Option 1 (Dell T5820 + RTX 3090 24 GB)**. Source the RTX 3090 from `torob.com` (320M–340M) or `stockland.ir` (364.5M), and ask the workstation seller to confirm:
   - Physical GPU length clearance and **two/three 8-pin PCIe power connectors** on the 950W PSU.
   - Option to swap the 4-core Xeon W-2104 for a **6- or 8-core Xeon W-2135 / W-2145**.
3. **Best Budget-Saver (278.1M Toman):** **Option 4 (HP Z440 + RTX 3060 12 GB + 32 GB ECC + 1 TB SSD)** if you want to save ~220M Toman while still running all project pipelines locally.

### Pre-Purchase Verification Checklist
- [ ] **Used/Stock GPU Stress Test:** Require a 15–30 minute FurMark / `nvidia-smi` thermal & memory test (check VRAM temps on RTX 3090/3080) and a written 7–30 day hardware test warranty.
- [ ] **Linux Compatibility:** Install **Ubuntu 22.04 LTS or 24.04 LTS** + NVIDIA driver 570+ (CUDA 12.x) to match [remote/requirements-server.txt](../remote/requirements-server.txt).
- [ ] **PSU Headroom:** Never run an RTX 3090 (350W) on a PSU below 850W–950W.
