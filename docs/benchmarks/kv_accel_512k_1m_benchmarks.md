# KV Acceleration (`ActKV-Lite` / `KVMem`) & 512K / 1M Ultra-Long Context Verification Benchmarks

This report records the verified end-to-end hardware benchmarks and Apple10 static/runtime audits for **P1 (`ActKV-Lite`)**, **P2 (`KVMem` UMA <-> NVMe 2-tier SSD)**, and **512K / 1M Ultra-Long Context** (`Dynamic YaRN`, fast-math-immune 48-bit `2π` RoPE range reduction, decoupled physical/logical `KvPagePool`, Chunked Prefill streaming eviction, multi-threaded NEON SDOT per-dimension Quest cold-page screening, `DFlash2` `> 256K` local sliding-window re-anchoring, and decoupled `Native MTP` safety).

All measurements were collected in isolated `ninfer-metal-serve` processes (`miv/` + `serve/`, zero Python / zero MLX runtime dependencies) across two physical hosts:
- **Apple M5 Ultra** (`80`-core Apple10 NAX GPU, `36` CPU cores, `256 GiB` UMA, `macOS 27`, Metal 4): [`scoltzero/Qwen3.8-27B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) (`model.miv` `14.331 GiB`, `mivfp4e`, `~4.52 bpw`, `64L` = `48` GDN + `16` Full-Attn, `rotary_dim=64`, `38` embedded `mtp.` tensors, `kv_arch_adapter=hybrid_gdn_full_attn`) paired with SpinQuant-$R_1$-synced companion drafters [`scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2) (`BF16`, `3.585 GiB`), [`scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-Q8`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-Q8) (`Q8`, `2.074 GiB`), and [`scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4) (`MIVFP4`, `1.268 GiB`; all `block_size=8`, `sliding_window=2048`).
- **Apple M4** (`10`-core GPU, `16 GiB` UMA, Metal 4): [`mlx-community/Qwen3.5-0.8B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit) (`24L` = `18` GDN + `6` Full-Attn, `kv_arch_adapter=hybrid_gdn_full_attn`).

> **Visual Overview**: Open the standalone **[Interactive Benchmark Dashboard](dashboard.html)** or browse the charts below directly in Markdown.

![512K and 1M ultra-long context linear prefill, bounded UMA, and 1M speculative decode](../assets/charts/kv-512k-1m-scaling.svg)

![Quantized SpinQuant-R1 DFlash2 companion size, UMA, and speed comparison](../assets/charts/dflash2-quantized-companions.svg)

![UMA 2-tier KV ActKV-Lite and KVMem NVMe acceleration on M5 Ultra and 16 GiB Apple M4](../assets/charts/kv-nvme-m5-m4-accel.svg)

---

## 1. M5 Ultra — 512K (`2.0×` YaRN) & 1M (`4.0×` YaRN) Ultra-Long Context (`Qwen3.8-27B-MIVFP4e`)

Configuration: `kv_dtype=affine4_g128`, `rope_scaling_mode=dynamic_yarn` (`orig_max=262,144`), `actkv_budget_tokens=16,384` (`B=16K`), `actkv_reserve_tokens=2,048` (`R=2K`), `actkv_sink_pages=2`, `prefix_cache_gb=1`, `kvmem_recall_top_pages=16`, 3 buried needles at `10% / 50% / 90%` depth, Turn 1 cold prefill + Turn 2 warm multi-turn continuation.

| Context / YaRN / Pool (`phys/log` pages) | Spec + KV Mode | T1 Prefill (`tok/s`) | T1 Dec (`tok/s`) | T1 NIAH | T2 TTFT | T2 Dec (`tok/s`) | T2 NIAH | Peak UMA | Evicted / NVMe / Recall | Spec Accept (T1 / T2) |
|---|---|---:|---:|:---:|---:|---:|:---:|---:|---|---|
| **505,626 tok** (`2.0×`, `1,259 / 8,704`) | `dflash2` + `actkv_lite` | `223.9s` (`2,258`) | `97.2` | **3/3** | `159.4 ms` | **`180.5`** | **3/3** | **`21.72 GiB`** | `7,650 pg` / `0 MB` / `0` | `2.24` / `5.20` acc/rnd |
| **505,626 tok** (`2.0×`, `1,259 / 8,704`) | `dflash2` + `kvmem_actkv` | `235.9s` (`2,143`) | `105.1` | **3/3** | `273.6 ms` | **`169.5`** | **3/3** | **`22.28 GiB`** | `7,682 pg` / `8.50 GiB` / `32` | `2.61` / `5.20` acc/rnd |
| **505,626 tok** (`2.0×`, `1,259 / 8,704`) | `mtp` + `kvmem_actkv` | `249.6s` (`2,026`) | `108.5` | **3/3** | `342.5 ms` | **`134.0`** | **3/3** | **`18.73 GiB`** | `7,682 pg` / `8.50 GiB` / `32` | `65.0%` / **`82.1%`** |
| **1,024,032 tok** (`4.0×`, `1,259 / 16,896`) | `dflash2` + `actkv_lite` | `453.0s` (**`2,260`**) | `88.7` | **3/3** | `213.6 ms` | **`160.6`** | **3/3** | **`21.75 GiB`** | `15,750 pg` / `0 MB` / `0` | `2.00` / `4.39` acc/rnd |
| **1,024,032 tok** (`4.0×`, `1,259 / 16,896`) | `dflash2` + `kvmem_actkv` | `479.0s` (**`2,138`**) | `99.7` | **3/3** | `373.0 ms` | **`171.3`** | **3/3** | **`22.58 GiB`** | `15,782 pg` / `17.46 GiB` / `32` | `2.38` / **`5.27`** acc/rnd |
| **1,024,032 tok** (`4.0×`, `1,259 / 16,896`) | `mtp` + `kvmem_actkv` | `507.1s` (**`2,019`**) | `104.8` | **3/3** | `434.0 ms` | **`138.3`** | **3/3** | **`19.05 GiB`** | `15,782 pg` / `17.89 GiB` / `32` | `60.8%` / **`91.1%`** |

### Key 512K → 1M Scaling Highlights

- **100% Retrieval (`36/36` NIAH)**: Every 512K and 1M configuration passed `3/3` needles (`10% / 50% / 90%`) on both Turn 1 and Turn 2.
- **Pure Linear `O(N)` Streaming Prefill**: Prefill rate stayed flat from 512K to 1M (`2,258 → 2,260 tok/s` `dflash2+actkv_lite`; `2,143 → 2,138 tok/s` `dflash2+kvmem_actkv`; `2,026 → 2,019 tok/s` `mtp+kvmem_actkv`).
- **True `O(1)` Bounded UMA (`13.4×` Decoupled Pool at 1M)**: Doubling context from 512K to 1M added only **`+0.03 GiB`** (`21.72 → 21.75 GiB`, `actkv_lite`), **`+0.30 GiB`** (`22.28 → 22.58 GiB`, `dflash2+kvmem_actkv`), and **`+0.32 GiB`** (`18.73 → 19.05 GiB`, `mtp+kvmem_actkv`).
- **Sub-450 ms Warm 1M Multi-Turn TTFT & Speculative Decoding**: `DFlash2` `> 256K` sliding-window local RoPE re-anchoring sustained **`160.6–171.3 tok/s`** at 1M Turn 2; decoupled `Native MTP` stayed 100% active on 1M Turn 2 at **`138.3 tok/s`** (`91.1%` acceptance) while multi-threaded NEON SDOT Quest screened `15,782` cold pages and recalled `16` NVMe pages inside `373–434 ms` TTFT.
- **`<= 256K` Lossless Parity & Cross-Tier Isolation**:
  - At `9,908` tokens (`dynamic_yarn`, `max_context=1M` vs `off`, `max_context=256K`): `rope_yarn_factor_effective == 1.0`, `rope_yarn_active == false`, **100% token-for-token parity** on both AR (`5.86s` vs `5.85s`) and DFlash2 (`4.86s` vs `4.86s`), with `46.5×` physical/logical pool decoupling (`352 / 16,384` pages).
  - Multi-turn cross-tier escalation (`orig_max=16K`, `dflash2 + kvmem_actkv`): Turn 1 (`8,737` → `1.0×`, `61.4 tok/s`) → Turn 2 (`25,259` → `2.0×`, `59.2 tok/s`) → Turn 3 (`51,080` → `4.0×`, `50.3 tok/s`) achieved **`3/3` exact recall** (`TIER-ESCALATE-7731`) with zero mixed Post-RoPE KV across tiers.

---

## 2. M5 Ultra — 64K & 128K Native Context (`Qwen3.8-27B-MIVFP4e`)

### 2.1 `off`-Mode `AR == MTP == DFlash2` Lossless Invariance (`128` tok greedy)

- Telemetry: `kv_arch_adapter=hybrid_gdn_full_attn`, `kv_accel_mode=off`, `kv_accel_active=false`.
- `bf16`: AR `60.95` / MTP `105.11–129.39` / DFlash2 `102.89–150.58 tok/s` (`AR(no-q5-t1) == MTP == DFlash2` 100% bit-exact on `2/2` prompts).
- `affine4_g128`: AR `60.29` / MTP `112.51–133.73` / DFlash2 `118.68–145.33 tok/s` (`MTP == DFlash2` 100% bit-exact on `2/2` prompts).

### 2.2 64K Long-Context (`65,573` tok, `w4a8` + `exact_nax`, `B=8,192`, `R=2,048`, `sink=2`)

| KV / Spec | Mode | T1 TTFT (`tok/s`) | T1 Dec (`tok/s`) | T2 TTFT | T2 Dec (`tok/s`) | Peak UMA | Active Pg | Evict / Offload / Recall | NIAH (T1 \| T2) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `affine4` AR | `off` | `34.40s` (`1,906`) | `52.19` | `113.0 ms` | `51.31` | `21.71 GiB` | `1,031` | `0` / `0 MB` / `0` | `3/3` \| `2/2` |
| `affine4` AR | `actkv_lite` | `34.48s` (`1,902`) | **`57.00` (`+9.2%`)** | **`100.6 ms` (`-11%`)** | **`55.97` (`+9.1%`)** | `21.72 GiB` | **`128`** | `903` / `0 MB` / `0` | **`3/3` \| `2/2`** |
| `affine4` AR | `kvmem_actkv` | `34.58s` (`1,896`) | **`56.70` (`+8.6%`)** | `145.2 ms` | **`55.89` (`+8.9%`)** | `22.62 GiB` | **`128`** | `919` / `1,041 MB` / `16` | **`3/3` \| `2/2`** |
| `affine4` MTP | `off` | `36.27s` (`1,808`) | `109.60` | `117.3 ms` | `126.44` | `22.62 GiB` | `1,030` | `0` / `0 MB` / `0` | `3/3` \| `2/2` |
| `affine4` MTP | `actkv_lite` | `36.21s` (`1,811`) | `109.46` | **`106.0 ms` (`-9.6%`)** | **`138.33` (`+9.4%`)** | `22.64 GiB` | **`128`** | `903` / `0 MB` / `0` | **`3/3` \| `2/2`** |
| `affine4` MTP | `kvmem_actkv` | `36.40s` (`1,802`) | `101.24` | `147.0 ms` | `123.32` | `23.53 GiB` | **`128`** | `919` / `1,041 MB` / `16` | **`3/3` \| `2/2`** |
| `affine4` DFlash2 | `off` | `34.46s` (`1,903`) | `100.27` | `108.5 ms` | `135.25` | `26.64 GiB` | `1,031` | `0` / `0 MB` / `0` | `3/3` \| `2/2` |
| `affine4` DFlash2 | `actkv_lite` | `34.53s` (`1,899`) | **`124.39` (`+24.1%`)** | **`95.7 ms` (`-11.8%`)** | **`157.82` (`+16.7%`)** | `26.65 GiB` | **`128`** | `903` / `0 MB` / `0` | **`3/3` \| `2/2`** |
| `affine4` DFlash2 | `kvmem_actkv` | `34.64s` (`1,893`) | **`123.16` (`+22.8%`)** | `141.3 ms` | **`145.14` (`+7.3%`)** | `27.57 GiB` | **`128`** | `919` / `1,041 MB` / `16` | **`3/3` \| `2/2`** |
| `bf16` AR | `off` | `37.69s` (`1,740`) | `45.19` | `246.1 ms` | `44.38` | `35.86 GiB` | `1,031` | `0` / `0 MB` / `0` | `3/3` \| `2/2` |
| `bf16` AR | `actkv_lite` | `37.90s` (`1,730`) | **`53.90` (`+19.3%`)** | **`113.3 ms` (`2.17×`)** | **`53.21` (`+19.9%`)** | `35.88 GiB` | **`128`** | `903` / `0 MB` / `0` | **`3/3` \| `2/2`** |
| `bf16` AR | `kvmem_actkv` | `38.69s` (`1,695`) | **`53.58` (`+18.6%`)** | `246.0 ms` | **`52.67` (`+18.7%`)** | `38.46 GiB` | **`128`** | `919` / `3,680 MB` / `16` | **`3/3` \| `2/2`** |

### 2.3 128K Long-Context (`131,109` tok, `affine4_g128`, `B=16,384`, `R=2,048`, `sink=2`)

| Spec | Mode | T1 TTFT (`tok/s`) | T1 Dec (`tok/s`) | T2 TTFT | T2 Dec (`tok/s`) | Peak UMA | Active Pg | Evict / Offload / Recall | NIAH (T1 \| T2) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| AR | `off` | `95.16s` (`1,378`) | `50.57` | `141.6 ms` | `49.65` | `27.38 GiB` | `2,055` | `0` / `0 MB` / `0` | `3/3` \| `2/2` |
| AR | `actkv_lite` | `95.60s` (`1,371`) | **`56.46` (`+11.6%`)** | **`111.9 ms` (`-21.0%`)** | **`55.44` (`+11.7%`)** | `27.41 GiB` | **`256`** | `1,799` / `0 MB` / `0` | **`3/3` \| `2/2`** |
| AR | `kvmem_actkv` | `95.85s` (`1,368`) | **`56.21` (`+11.2%`)** | `156.8 ms` | **`55.25` (`+11.3%`)** | `29.22 GiB` | **`256`** | `1,815` / `2,056 MB` / `16` | **`3/3` \| `2/2`** |
| MTP | `off` | `101.04s` (`1,298`) | `89.51` | `153.4 ms` | `114.77` | `28.65 GiB` | `2,055` | `0` / `0 MB` / `0` | `3/3` \| `2/2` |
| MTP | `actkv_lite` | `101.13s` (`1,296`) | **`109.17` (`+22.0%`)** | **`123.5 ms` (`-19.5%`)** | **`127.05` (`+10.7%`)** | `28.66 GiB` | **`256`** | `1,799` / `0 MB` / `0` | **`3/3` \| `2/2`** |
| MTP | `kvmem_actkv` | `101.40s` (`1,293`) | **`108.13` (`+20.8%`)** | `175.7 ms` | **`117.32` (`+2.2%`)** | `30.48 GiB` | **`256`** | `1,815` / `2,056 MB` / `16` | **`3/3` \| `2/2`** |
| DFlash2 | `off` | `95.23s` (`1,377`) | `84.46` | `137.3 ms` | `116.78` | `32.32 GiB` | `2,055` | `0` / `0 MB` / `0` | `3/3` \| `2/2` |
| DFlash2 | `actkv_lite` | `95.42s` (`1,374`) | **`98.49` (`+16.6%`)** | **`107.7 ms` (`-21.6%`)** | **`136.86` (`+17.2%`)** | `32.33 GiB` | **`256`** | `1,799` / `0 MB` / `0` | **`3/3` \| `2/2`** |
| DFlash2 | `kvmem_actkv` | `95.60s` (`1,371`) | **`97.97` (`+16.0%`)** | `153.0 ms` | **`140.68` (`+20.5%`)** | `34.15 GiB` | **`256`** | `1,815` / `2,056 MB` / `16` | **`3/3` \| `2/2`** |

### 2.4 Multi-Session NVMe Archive & Restore (`17,177` tok × 3 Sessions A → B → C → A, `prefix_cache_gb=0.5`)

Archives and restores Full-Attention KV pages + all `48` GDN `uma_slab` recurrent states + embedded MTP checkpoint across sessions exceeding UMA `prefix_cache_gb`:

| Spec | Mode | A1 Cold TTFT | A2 Switchback TTFT | Speedup vs `off` | NVMe Offloaded | `kvmem_session_restores_total` | Output Match vs `off` |
|---|---|---:|---:|---:|---:|---:|---|
| AR | `off` | `6.79s` | `6.545s` | `1.00×` | `0 MB` | `0` | baseline (`ARCHIVE-KEY-5284 CONFIRMED`) |
| AR | `kvmem` | `6.57s` | **`1.036s`** | **`6.32×`** | `901.1 MB` | **`1`** | **100% exact** |
| AR | `kvmem_actkv` | `6.59s` | **`0.729s`** | **`8.98×`** | `1,072.1 MB` | **`1`** | **100% exact** |
| MTP | `off` | `6.83s` | `6.796s` | `1.00×` | `0 MB` | `0` | baseline (`ARCHIVE-KEY-5284 CONFIRMED`) |
| MTP | `kvmem` | `6.89s` | **`1.059s`** | **`6.42×`** | `939.1 MB` | **`1`** | **100% exact** |
| MTP | `kvmem_actkv` | `6.87s` | **`0.770s`** | **`8.82×`** | `1,109.0 MB` | **`1`** | **100% exact** |

### 2.5 Quantized SpinQuant-$R_1$ `DFlash2` Companions (`BF16` vs `Q8` vs `MIVFP4`)

Apples-to-apples M5 Ultra comparison on [`scoltzero/Qwen3.8-27B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) (`affine4_g128`, `w4a8` + `exact_nax`) comparing embedded `Native MTP` against all three published SpinQuant-$R_1$-synced `DFlash2` draft companions:

**A. 3-Prompt 256-Token Greedy Suite (Coding / Reasoning / Structured — 100% `0-ULP` Verify Parity across MTP & all 3 DFlash2 variants):**

| Mode / Companion Repo | `model.miv` Size | Avg `tok/s` | Peak `tok/s` | Per-Prompt (`Code / Reason / Struct`) | Acc/Rnd | Acc % | Peak UMA | `0-ULP` Verify |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `AR (none)` | — | `59.54` | `59.59` | `59.6 / 59.5 / 59.5` | — | — | `15.88 GiB` | Baseline |
| `Native MTP` (embedded) | — | `107.78` | `113.22` | `113.2 / 110.2 / 99.9` | `1.75` | `48.9%` | `16.27 GiB` | `3/3 (100%)` |
| [`DFlash2` (`BF16`, $R_1$)](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2) | `3.585 GiB` (`16.0 bpw`) | `110.94` | `121.03` | `121.0 / 116.4 / 95.4` | `2.12` | `30.9%` | `20.47 GiB` | `3/3 (100%)` |
| [`DFlash2-Q8` (`8.5 bpw`, `45.43 dB` SQNR, $R_1$)](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-Q8) | `2.074 GiB` (**`-42.1%`**) | **`116.38`** (`+4.9%`) | `125.17` | `125.2 / 123.7 / 100.3` | `2.08` | `30.3%` | **`18.77 GiB`** (`-1.70 GiB`) | `3/3 (100%)` |
| [`DFlash2-MIVFP4` (`4.5 bpw`, `21.69 dB` SQNR, AWQ+FWHT64+$R_1$)](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4) | **`1.268 GiB`** (**`-64.6%`**) | **`119.71`** (`+7.9%`) | **`127.62`** | `127.6 / 127.6 / 103.9` | `2.00` | `29.1%` | **`17.86 GiB`** (`-2.61 GiB`) | `3/3 (100%)` |

*(Controlled `position_coupled_v1` `T=0, D=7` A/B sweep with `723` `affine_nax` kernels at `0 B` spill: `DFlash2-BF16` `134.63 tok/s` [`6.03 ms` draft] → `DFlash2-Q8` **`142.88 tok/s` [`+6.1%`, `4.41 ms`]** → `DFlash2-MIVFP4` **`151.72 tok/s` [`+12.7%`, `2.92 ms`]**.)*

**B. `96K` (`95,985` tok) `4.0×` Dynamic YaRN (`orig_max=32K`) + `kvmem_actkv` (`B=8K, R=2K`, 3-Needle NIAH @ `10%/50%/90%`):**

| Companion Draft | TTFT | Decode (`tok/s`) | Acc/Rnd | NIAH | Evicted / NVMe Offload / Recalled | Peak UMA |
|---|---:|---:|---:|:---:|---|---:|
| `DFlash2-Q8` (`2.074 GiB`) | `39.5s` | **`119.4`** | `4.17` | **3/3 (100%)** | `1,389 pg` / `—` / `16 pg` | `19.87 GiB` |
| `DFlash2-MIVFP4` (`1.268 GiB`) | `39.4s` | **`127.1` (`+6.4%` vs Q8)** | `4.17` | **3/3 (100%)** | `1,389 pg` / `1,573.5 MB` / `16 pg` | **`18.97 GiB` (`-0.90 GiB`)** |

---

## 3. Local 16 GiB Apple M4 — Small-UMA Decoupled Streaming & Multi-Session Benchmarks (`Qwen3.5-0.8B-MLX-4bit`)

*Silicon note*: Measured on a **16 GiB Apple M4 (10-core GPU, Metal 4)** to validate small-UMA streaming correctness and NVMe tiering (never presented as M5 Ultra throughput).

### 3.1 `524K` Decoupled Streaming Pool + `4.0×` Dynamic YaRN (`affine4_g128`)

- Configuration: `max_context=524,288`, `rope_scaling_mode=dynamic_yarn` (`orig_max=8,192`), `kv_accel_mode=kvmem_actkv` (`B=2,048`, `R=512`, `sink=2`, `prefix_cache_gb=0`).
- **Decoupled Pool Geometry**: `kv_physical_pool_pages = 104` vs `kv_logical_max_pages = 8,192` (**`78.8×` decoupled**).
- **Measured Result**: Streamed **`17,689` tokens (`2.66×` physical pool cap)** in `94.01s` at **`0.70 GiB` peak UMA**, `245` pages stream-evicted, `84.19 MB` NVMe offloaded, `rope_yarn_factor_effective = 4.0` (`rope_yarn_active = true`), **`3/3` exact NIAH** (`M4-STREAM-8842`, `M4-POOL-3197`, `M4-YARN-6025`).

### 3.2 64K+ & 128K Long-Context (`Qwen3.5-0.8B`, 3 Needles @ `8% / 50% / 98%`)

| Prompt / KV Format / Budget | Mode | T1 NIAH | T1 Dec (`tok/s`) | T2 Dec (`tok/s`) | T2 Warm TTFT | Steady Active Pg | Evicted Pg | NVMe Offload | Recalled Pg | Peak UMA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`74,372` tok**, `bf16`, `B=8,192, R=2,048` | `off` | **3/3** | `30.30` (`1.00×`) | `35.30` (`1.00×`) | `417.3 ms` | `1,167` | `0` | `0 MiB` | `0` | `4,321.1 MiB` |
| **`74,372` tok**, `bf16`, `B=8,192, R=2,048` | `actkv_lite` | **3/3** | **`56.86` (`1.88×`)** | **`64.47` (`1.83×`)** | **`138.4 ms` (`3.02×`)** | **`128`** (`9.1×` less) | `1,039` | `0 MiB` | `0` | `4,321.6 MiB` |
| **`74,372` tok**, `bf16`, `B=8,192, R=2,048` | `kvmem_actkv` | **3/3** | **`61.51` (`2.03×`)** | **`56.90` (`1.61×`)** | **`206.5 ms` (`2.02×`)** | **`144`** (`8.1×` less) | `1,055` | `795.4 MiB` | `16` | `4,836.7 MiB` |
| **`131,169` tok**, `affine4_g128` + `sage2+minf`, `B=16,384, R=2,048` | `off` | **3/3** | `31.80` (`1.00×`) | `36.98` (`1.00×`) | `10,195.8 ms` | `2,054` | `0` | `0 MiB` | `0` | `3,445.1 MiB` |
| **`131,169` tok**, `affine4_g128` + `sage2+minf`, `B=16,384, R=2,048` | `actkv_lite` | **3/3** | **`55.26` (`1.74×`)** | **`61.26` (`1.66×`)** | **`1,428.3 ms` (`7.14×`)** | **`256`** (`8.0×` less) | `1,798` | `0 MiB` | `0` | `3,442.1 MiB` |
| **`131,169` tok**, `affine4_g128` + `sage2+minf`, `B=16,384, R=2,048` | `kvmem_actkv` | **3/3** | **`62.53` (`1.97×`)** | **`70.63` (`1.91×`)** | **`1,409.9 ms` (`7.23×`)** | **`272`** (`7.6×` less) | `1,814` | `389.7 MiB` | `16` | `3,499.5 MiB` |

### 3.3 Multi-Session NVMe Switching (`prefix_cache_gb=0.06`, 3 × `3,927`-tok Sessions A → B → C → A Turn 2)

| Mode | A1 Cold TTFT | NVMe Offloaded | A2 Switchback Cached | A2 Switchback TTFT | TTFT Speedup | `kvmem_session_restores_total` | Output Match |
|---|---:|---:|---:|---:|---:|---:|---|
| `off` | `13,451.0 ms` | `0 B` | `0` | `14,271.8 ms` | `0.94×` | `0` | Exact (`839201`) |
| `kvmem` | `14,096.7 ms` | **`208.1 MB`** | **`3,942 / 3,952`** | **`288.2 ms`** | **`48.91×`** | **`1`** | **Bit-exact** |
| `kvmem_actkv` | `14,209.9 ms` | **`208.1 MB`** | **`3,942 / 3,952`** | **`290.7 ms`** | **`48.88×`** | **`1`** | **Bit-exact** |

---

## 4. Native Apple10 Hardware Limits, Architecture Coverage & Test Gates

- **Apple10 SRAM (`<= 16 KiB`) & `0 B` Register-Spill Audit**: `python3 scripts/verify_apple10_sram_spills.py --all` passed Layers 1–4 on native Apple M5 Ultra (`apple10_host=true`, `layer2_agx_spill_enforced=true`, `layer3_archive_serialized=true`, `layer4_shader_validation_smoke=true`). Across all **8 modified/new `.metallib` libraries** — including `omlx_m5_attention_page_score.metallib` (`13/13` kernels, `max_sram=4,480 B`, `0 B` spill), all `12` `*_yarn` kernels, `omlx_m5_draft_cache_reanchor_rope`, `7` updated DFlash2 RoPE kernels, `omlx_m5_mtp_qk_norm_rope_yarn`, and all attention/MLA kernels — maximum static TG SRAM is **`15,872 B` (`< 16 KiB`)** with **`0 B` register spill**.
- **Clean-Mac Zero-Python / Zero-MLX Linkage**: `otool -L` on `ninfer-metal-serve`, `mseries_backendd`, and `omlx_m5_kv_accel_runtime_tests` links strictly Apple system frameworks (`Metal`, `Foundation`, `CoreFoundation`, `IOKit`, `IOSurface`, `libc++`, `libSystem`, `libobjc`).
- **Automated Test Suites (100% PASS on both Local M4 and M5 Ultra, incl. `MTL_SHADER_VALIDATION=1`)**:
  - `omlx_m5_kv_arch_adapter`, `omlx_m5_kv_page_pool_actkv` (compaction, COW refcounts, streaming LRFU, NEON SDOT Quest screening), `omlx_m5_nvme_kv_tier` (CRC32 corruption fallback, LRU quota eviction, 16-way concurrent writes), `omlx_m5_kv_accel_runtime` (**`11/11` suites** in `5.14s` on M5 Ultra / `6.64s` on M4), `omlx_m5_serve_e2e`, `omlx_m5_p04_tf_equality` (`AR == MTP == DFlash2` 0-ULP), `omlx_m5_p05_page_pool`, `omlx_m5_deepseek_mla`, plus `cd miv-app && swift test` (**`25/25` PASS**) and `plutil -lint` (`en` / `zh-Hans`).
- **Model-Architecture Adapter Matrix**:
  - `full_attention` (`PureFullAttentionAdapter`): all layers participate in P1 eviction & P2 page/session NVMe (`bf16`, `affine4_g128`) — verified via unit & GPU runtime suites (`kv_arch_adapter`, `kv_accel_runtime`).
  - `hybrid_gdn_full_attn` (`HybridGdnFullAttnAdapter`): `full_attention` layers participate in P1 eviction & P2 page recall; `linear_attention` (GDN) layers are `exempt_from_eviction`, never backtracked on recall, and archived/restored atomically as `uma_slab` checkpoints in P2 session offload — verified via unit/GPU suites + **live M5 Ultra `Qwen3.8-27B-MIVFP4e` (64K/128K/512K/1M + multi-session)** & **live M4 `Qwen3.5-0.8B` (64K/128K/524K + multi-session)**.
  - `mla_latent` (`MlaLatentAdapter`): 64-token paged `c_kv + k_pe` latent cache + decoupled RoPE (`bf16`), with explicit fail-safe fallback to `off` + canonical `kv_accel_inactive_reason` for unsupported subpaths — verified via unit & GPU paged MLA/fallback tests (`kv_arch_adapter`, `kv_accel_runtime` Suite 3, `deepseek_mla`).

---

[Back to Documentation Index](../README.md) · [Back to Repository Root](../../README.md)
