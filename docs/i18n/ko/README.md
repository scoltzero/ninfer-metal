<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Apple M5 시리즈를 위한 순수 Metal 4 / NAX 추론 엔진 — 모델 아키텍처별 맞춤 최적화.</strong>
</p>

<p align="center">
  <a href="https://github.com/scoltzero/ninfer-metal/stargazers"><img src="https://img.shields.io/github/stars/scoltzero/ninfer-metal?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases"><img src="https://img.shields.io/github/downloads/scoltzero/ninfer-metal/total?style=flat-square" alt="GitHub Downloads" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases/tag/v0.2.4"><img src="https://img.shields.io/badge/release-v0.2.4-264742?style=flat-square" alt="Latest Release v0.2.4" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20M5%20Series%20%C2%B7%20macOS%2027%2B-18181b?style=flat-square" alt="Platform Apple M5 Series macOS 27+" />
  <img src="https://img.shields.io/badge/backend-Pure%20Metal%204%20%2F%20NAX%20%2B%20Dual--ANE-4b6268?style=flat-square" alt="Backend Pure Metal 4 / NAX + Dual-ANE" />
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-52525b.svg?style=flat-square" alt="License GPL-3.0" /></a>
</p>

<div align="center">

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | [繁體中文](../zh-TW/README.md) | [日本語](../ja/README.md) | **한국어** | [Español](../es/README.md) | [Français](../fr/README.md) | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`**(코어 코드명 **`miv`**)은 **Apple10(`MTLGPUFamilyApple10+`, Apple M5 시리즈 및 이후 기종, `macOS 27+`) 전용** 순수 C++20, Objective-C++, **Metal 4 / NAX** 로컬 LLM 추론 엔진입니다(제이 Python, 제로 MLX). M4 및 이전 세대 Mac(Apple9 이하)은 **원격 클라이언트로만 사용 가능**하며(`MIV.app` External 모드 또는 HTTP 클라이언트 스크립트), 추론 엔진은 구형 GPU에서 시작 즉시 명확한 오류와 함께 종료됩니다. 서로 다른 모델들을 하나의 범용 커널 경로에 억지로 맞추는 대신, `miv`는 자체 개발 **`MIVFP4e`** 가중치 인코딩과 아키텍처 및 지오메트리 맞춤형 Metal 4 마이크로커널을 결합하여 Apple Silicon을 물리적 대역폭과 연산 루프라인의 한계까지 끌어올립니다.

- **무의존 베어 메탈(`miv/`)**: Apple 시스템 프레임워크에만 링크되는 네이티브 Mach-O 바이너리와 사전 컴파일된 Metal 4 `.metallib` 셰이더 — 런타임 시 Python, MLX, Xcode 또는 Homebrew 의존성이 전혀 없습니다.
- **아키텍처 및 지오메트리 맞춤형 마이크로커널**: 아키텍처 및 지오메트리 단위로 물리적으로 격리된 Metal 4 NAX, Compute ICB, Dual-ANE 커널(`SIMD QMV`, `0-ULP` Verify, `INT8×INT8 W4A8`, `GDN`, `QSA`, `4-Stream HC`, `PLE`)이 모든 `.metallib`에서 `0 B` AGX 레지스터 스필을 보장합니다.
- **자체 `MIVFP4e` 포맷(`encoder/` + `packer/`)**: 하드웨어 공동 설계된 5단계 오프라인 양자화(SpinQuant + AWQ + FWHT-64 + GPTQ + Simulated-A8 MACaQ)로 단일 `1.0×` 가중치 복사본에서 디코딩, 추측 검증, 프리필을 모두 처리합니다.
- **내장 Rust SMG 게이트웨이(`serve/`)**: Shepherd Model Gateway(`smg`) 기반의 프로덕션 OpenAI & Anthropic HTTP/SSE 서버로, 9-Harness 호환성(Claude Code, Codex 등) 및 통합 L3 표준 도구 턴 `PostDecode` 캐싱을 지원합니다.
- **초장문 컨텍스트 및 계층형 UMA 메모리**: `affine4_g128` KV, 롤링 프리픽스 캐싱, 온디맨드 SSD `mmap` PLE 오프로딩, 최대 `1M` 토큰까지 지원하는 `ActKV-Lite + KVMem + Dynamic YaRN` 2계층 UMA/NVMe 컨텍스트 확장을 제공합니다.
- **독립형 macOS 데스크톱 앱(`miv-app/`)**: `ninfer-metal-serve`, 오프라인 웹 UI, 원클릭 `MIVFP4e` 양자화 스튜디오, `256K/512K/1M` KV 프리셋, 클라이언트 하네스 설정 생성기를 번들링한 네이티브 SwiftUI **`MIV.app`**.

| 디렉터리 | 산출물 | 역할 |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV 코어** | 순수 C++20 / ObjC++ / Metal 4 NAX & Dual-ANE 런타임(`libomlx_m5_core_runtime.a`), `.metallib` 마이크로커널, `mseries_backendd`, `m5rt_runner` |
| [`serve/`](../../../serve/) | **독립형 서버** | 내장 Rust `smg` 게이트웨이 탑재 `ninfer-metal-serve`, 9-Harness 호환성, L3 도구 턴 캐시, `/metrics`, `start_ninfer_serve.sh` *(기존 `cpp-httplib`는 링크 없이 `serve/legacy/`에 아카이브됨)* |
| [`encoder/`](../../../encoder/) | **MIVFP4 / MIVFP4e / MIVT2.5e 인코더** | 5단계 오프라인 양자화기 & `MXFP4`/`NVFP4` 트랜스코더(`m5_mivfp4_quantize.py`) 및 `DeepSeek-V4.1-Flash-1214` 로컬 Trellis 인코더(`m5_mivt_quantize.py`) |
| [`packer/`](../../../packer/) | **아티팩트 패커 & 감지기** | `< 5 ms` 2계층 호환성 감지기(`inspect-source`) & 단일 복사본 `.miv` v2/v2.1 NAX 프리타일러(`m5_artifact.py`) |
| [`miv-app/`](../../../miv-app/) | **MIV 데스크톱 앱** | macOS용 독립형 SwiftUI **`MIV.app`** |

---

## 빠른 시작

### 1. `MIV.app` 실행 (가장 빠름)

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

### 2. 소스에서 코어 및 서버 빌드 (제로 Python / 제로 MLX)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DOMLX_M5_BUILD_NAX_METALLIB=ON -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 3. `MIVFP4e`로 양자화 및 서빙 시작

```bash
# BF16 / FP16 / FP8을 MIVFP4e로 양자화 (드래프트 페어링 시 --dflash2-dir /path/to/raw-dflash2 --dflash2-quant mivfp4 추가)
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/model-mivfp4e --tier mivfp4e

# 독립형 OpenAI / Anthropic 서버 시작 (기본 포트 8080, serve/config/ninfer-metal.toml 자동 로드)
./serve/scripts/start_ninfer_serve.sh /path/to/model-mivfp4e
```

> **전체 설치 및 고급 설정**:
> - **[시작하기 및 구성 가이드](../../getting-started.md)** — 전체 빌드 플래그, `packer/` 호환성 검사 및 포맷 라우팅, **`512K / 1M` `Dynamic YaRN + ActKV-Lite + KVMem` 스위치**, `ninfer-metal.toml` 레퍼런스, Path B `--providers-dir`, 클린 Mac 릴리스 패키징.
> - **[DFlash2 컴패니언 및 SpinQuant $R_1$ 페어링 규칙](../../getting-started.md#24-dflash2-companion-quantization--spinquant-r_1-pairing-rule)** — BF16/Q8/MIVFP4 드래프트의 정확한 $R_1$ 페어링 워크플로, SHA-256 검증, Heretic 호환성, Qwen4 DFlash2 안내.

---

## 지원 모델

`ninfer-metal`은 자체 **`MIVFP4e`** / **`MIVT2.5e`** 포맷(`27B–180B` 모델용 단일 복사본 `4.5–4.7 bpw` 혼합 Gauss-FP4 + 선별적 Q8 보호 + `FWHT-64` + NAX 프리타일링, 256 GiB M5 Ultra `763B`용 `~2.55 bpw` 혼합 2.5/3-bit Trellis 양자화)으로 다음 5개 플래그십 모델에 대해 최고 수준의 실리콘 극한 최적화를 집중 수행합니다.

| 모델 | 아키텍처 & 지오메트리 | 권장 포맷 | 모델 확보 방법 | 비고 & 권장 동시성 |
|---|---|---|---|---|
| **Qwen3.8-27B** | 3:1 GDN + GQA Dense (`27B`, 64L = 48 GDN + 16 GQA, `H=5120`) | **`MIVFP4e`**<br>*(선택 `DFlash2-MIVFP4` 또는 내장 `MTP`)* | • **공식 HF 미러**: [`scoltzero/Qwen3.8-27B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e) *(+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4))*<br>• **로컬 인코딩**: [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B)에서 `encoder/`로 원클릭 양자화 (+ 드래프트는 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)) | **권장 동시성: `B = 1–4`** *(256 GiB M5 Ultra; 96 GiB에서는 `B = 1–2`)*. 무손실 VLM 비전 타워 포함 `15.24 GiB` 아티팩트(텍스트 모드 오버헤드 `0 B`); `512K / 1M` `Dynamic YaRN` + `ActKV-Lite` / `KVMem` 검증 완료. 인코딩 원본: 베이스 [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) & DFlash2 BF16 [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). |
| **Muse-Glimmer-1.5-30B** | 3:1 SWA-2048 + Global NoPE Dense (`30.5B`, 52L = 39 SWA + 13 Global, `H=6656, hd=128, GQA=16`, Sandwich CenteredRMSNorm, ATEM) | **`MIVFP4e`**<br>*(권장 `DFlash2-MIVFP4`, 네이티브 `block_size=16`)* | • **공식 HF 미러**: [`scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e) *(+ [`DFlash2-MIVFP4`](https://huggingface.co/scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4))*<br>• **로컬 인코딩**: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)에서 `encoder/` 양자화 (+ 공식 드래프트 [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)) | **권장 동시성: `B = 1–4` (최대 `B = 8`)** *(256 GiB M5 Ultra; 96 GiB에서는 `B = 1–2`)*. 무손실 VLM 타워 포함 `18.99 GiB`(`4.75 bpw` / 텍스트 트렁크 `4.56 bpw`, `30.47 dB` SQNR; 텍스트 전용 `15.40 GiB`); 네이티브 `1M`(Passkey `32K–128K 9/9`, `256K 3/3`), 공식 하이브리드 KV(`39L SWA BF16 + 13L Global Affine4_g128`), 네이티브 `b=16` Tree16 + `M=16` `B=4 × 4-node` 마이크로 트리(`Prefill 32K 2,501 tok/s`, `W3 459.9 ms p50`, `Conc B=4 8K 267.5–319.3 agg tok/s`). `reasoning_effort`(`low`/`medium`/`high`/`xhigh`, 기본 `xhigh`) 전용 — Anthropic `thinking={"type":"disabled"}` 전송 금지. |
| **Qwen3.8-Flash-Next** | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`180B-A6.04B`, 48L = 36 GDN + 12 QSA, `512×10`, `H=2560, R=320`) | **`MIVFP4e` (`P3v2` 3-파일)**<br>*(권장 `incoai` `DFlash2-Q8` / `MIVFP4`, 또는 컴패니언 `mtp.miv`)* | • **공식 HF 미러**: *미게시 (출시 예정)*<br>• **로컬 인코딩 (`P3v2`)**: `encoder/m5_mivfp4_quantize.py`로 BF16 → 3-파일 분리 **`P3v2`**(`model.miv` `66.85 GiB` + `mtp.miv` `1.38 GiB` + `engram.miv` `q6` `41.72 GiB`) 컴파일 (`--tier mivfp4e --closed-loop --expert-closed-loop --target-bpw 4.5066 --hc-snr-fallback-db 18.5 --mtp-output-mode separate --ple-output-mode separate --ple-layout row_interleaved --ple-format q6 --resume`)<br>• **단독 `q6`/`q4` Engram 내보내기**: 180B 트렁크 재인코딩 없이 `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4} --engram-output <path>`로 BF16에서 직접 `q6`(`41.72 GiB`) 또는 컴팩트 `q4`(`29.80 GiB`) 행 인터리브 `engram*.miv` 내보내기 | **권장 동시성: `B = 1–2`** *(256 GiB M5 Ultra; `B = 2`는 전용 `MAX_ROWS=8` Verify 및 2-슬롯 packed PLE 스테이징 보유)*. 분리된 `q6`(`41.72 GiB`) 또는 `q4`(`29.80 GiB`) 행 인터리브 PLE(`--engram-artifact` / `MIV.app` 선택기)는 속도 저하 없는 SSD `mmap` 오프로드를 지원(`--ple-residency mmap` 또는 `MIV.app` **SSD Offload**, `0 B` GPU PLE로 `41.8 / 29.9 GiB` UMA 절약); `DFlash2`는 컴패니언 `mtp.miv`를 자동 건너뜀(`-15.72 GiB` 디스크/UMA 분리). |
| **Qwen4-35B-A3B** | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`) | **`MIVFP4e` (3-파일)**<br>*(워크로드별 선택: `B=1` Thinking은 `Q8-v2`, 코드 / 노씽킹 / `T=0` / `B≥2` 동시성은 `Q8-v1`; 또는 `mtp.miv`)* | • **공식 HF 미러** *(권장: **`Q8 v1 / v2`** 다운로드)*:<br>  - 메인: [`scoltzero/Qwen4-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e)<br>  - 드래프트 **`v1 Q8`** (`incoai` 기반): [`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) · BF16 원본: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)<br>  - 드래프트 **`v2 Q8`** (`ThinkDistill`): [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) · BF16 마스터: [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)<br>  - `incoai` 업스트림 원본: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)<br>• **로컬 인코딩**: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)에서 `encoder/` 양자화 (`q6`/`q4` Engram은 `--engram-only --ple-layout row_interleaved --ple-format {q6\|q4}`로 별도 추출) | **권장 동시성: `B = 1–4` (최대 `B = 8`)** *(256 GiB M5 Ultra)*. Stage 6D 동적 KV Slab(단일 `41.1–47.2 GiB` / `B=4` `52.04 GiB`); `--ple-residency mmap`으로 `16.8 / 12.0 GiB` UMA 절약. **`v1 / v2` 선택 기준**: **`v2`**는 Thinking(`W2_SEEDED AL +4.4%`); **`v1`**은 코드 / 노씽킹 / `T=0` / `B≥2` 동시성(`W1 AL +4.8%`, `W4 AL +37.3%`, `Conc B=4 +4.7%`); `W3` 동등. |
| **Qwen4-35B-A3B**<br>*(`heretic-mlx` Trial 33 · 검열 해제판)* | GDN + QSA + 4-Stream HC + N-gram PLE MoE (`35B-A3B`, 40L = 30 GDN + 10 QSA, `256×8`, `H=2048, R=256`) · `heretic-mlx` ARA (`L19–28`, 거절률 `85→7/100`, KL `0.0526`) | **`MIVFP4e` (3-파일)**<br>*(동일 `DFlash2-Q8-v1 / v2` 또는 `mtp.miv`)* | • **공식 HF 미러**: [`scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33) *(3-파일 `model.miv` + `mtp.miv` + `engram.miv` `q6` / `engram_q4.miv` `q4` + `reproduce/` ARA 델타)*<br>• **호환 드래프트**: [`DFlash2-Q8-v1`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1) / [`DFlash2-Q8-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2) *(공유 SpinQuant $R_1$ 기저)*<br>• **내보내기 도구**: [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx) *(`Qwen4-35B-A3B-MIVFP4e` 기반 인플레이스 ARA 추출)* | **권장 동시성: `B = 1–4` (최대 `B = 8`)** *(256 GiB M5 Ultra)*. `Qwen4-35B-A3B-MIVFP4e`의 **`heretic-mlx` 검열 해제 파생 모델**(`selected_trial=33`, `Refusals 85/100 → 7/100`, `KL = 0.0526`). 3-파일 분리 레이아웃(`4.71 bpw`, `q6`/`q4` Engram + SSD `mmap` 오프로드), 무손실 VLM 비전 타워 및 `DFlash2-Q8 v1/v2` 호환성 유지. |
| **DeepSeek-V4.1-Flash-1214** | MLA/CSA2 + 4-Stream Sinkhorn HC + 16M 어휘 Engram MoE (`763B`, 40L, `384×6 + 1 shared`, `H=5120, win=128, topk=512`, 네이티브 `1M` 컨텍스트, 내장 3L `DSpark` MTP) | **`MIVT2.5e` (3-파일, 256 GiB 티어)**<br>*(내장 3L `DSpark` MTP `mtp.miv` + SSD 오프로드 `engram.miv` `fp8`/`q6`)* | • **공식 HF 미러**: *로컬 인코딩 전용(사전 양자화 HF 미러 미제공 — `encoder/` 또는 `MIV.app` 양자화 스튜디오로 직접 빌드)*<br>• **로컬 인코딩 (`MIVT2.5e`)**: 공식 [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)를 `encoder/m5_mivt_quantize.py --source <dir> --output-dir <out> --tier A --engram-format fp8 --resume --metal-dir <encoder-tools>`로 변환 *(먼저 `sh encoder/metal/build.sh <encoder-tools>`로 Metal Trellis 도구 빌드; `--engram-format q6`로 SSD 약 40 GB 절약)* | **권장 동시성: `B = 1–4`** *(256 GiB M5 Ultra, `iogpu.wired_limit_mb=256000` 필요; 512 GiB는 `MIVFP4e` 티어 지원)*. Tier-A 3-파일 분리 레이아웃(`model.miv` `198.94 GB` + `mtp.miv` `5.57 GB` = `204.51 GB` 상주 + `engram.miv` `202.76 GB` FP8 0-ULP / `~162 GB` Q6 SSD 오프로드, `0 B` GPU Engram); 네이티브 `FP4` CSA2 KV, CED Prefill(`32K 3,556 / 128K 3,669 / 256K 3,524 tok/s`), `B=1 AR 65–68 / MTP 98–155 tok/s`, 배치 `DSpark` MTP(`B=2 131–146 / B=4 154–173 tok/s`), `Passkey 32K–256K 4/4` 및 `W3 11/11`. |

<details>
<summary><strong>기타 지원 모델 (Other Supported Models)</strong> (범용 마이크로커널 경로 — Qwen3.6 / Qwen3.5 / Qwen3 / Llama 3 / Mistral &amp; 커뮤니티 oQ4e / MXFP4 / NVFP4)</summary>

<br />

`python3 packer/m5_artifact.py inspect-source --source <dir> --json`을 통과하는 모든 모델은 하드코딩된 모델명 화이트리스트 없이 `miv/`에서 네이티브로 실행됩니다. 아래 체크포인트들은 범용 경로를 통해 실행됩니다(전용 플래그십 극한 최적화 미적용):

| 모델 / 패밀리 | 아키텍처 & 포맷 | 확보 / 지원 방식 | 검증 참고사항 |
|---|---|---|---|
| **[`scoltzero/Qwen3.6-35B-A3B-MIVFP4e`](https://huggingface.co/scoltzero/Qwen3.6-35B-A3B-MIVFP4e)** | 3:1 GDN + GQA 하이브리드 MoE (`256×8`) · `MIVFP4e` (`19.51 GiB`, 무손실 VLM 타워) | 공식 HF 미러 또는 [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)에서 `encoder/`로 생성 | M5 Ultra 검증 완료 (`1,086` 페이로드 객체, Native MTP `208.9 tok/s`); KVMem/YaRN은 별도 스윕 미실시 |
| **[`OsaurusAI/Qwen3.6-35B-A3B-mxfp4`](https://huggingface.co/OsaurusAI/Qwen3.6-35B-A3B-mxfp4)** · **[`Jundot/Qwen3.6-35B-A3B-oQ4e-mtp`](https://huggingface.co/Jundot/Qwen3.6-35B-A3B-oQ4e-mtp)** | 3:1 GDN + GQA 하이브리드 MoE (`256×8`) · `MXFP4` / `oQ4e` | `packer/m5_artifact.py convert --nax-pretile` | M5 Ultra 검증 완료 (MXFP4 B=1 `216.4 tok/s`, B=8 AR `846.3 tok/s`) |
| **[`Qwen/Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B)** | 3:1 GDN + GQA Dense (`27B`) · `BF16` → `MIVFP4e` | `encoder/` 또는 `packer/` | 과거 B0–B3 밀집 하이브리드 검증 |
| **[`mlx-community/Qwen3.5-0.8B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-0.8B-MLX-4bit)** · **[`Qwen3.5-4B-MLX-4bit`](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit)** | 3:1 GDN + GQA Dense · `oQ` 4-bit 아핀 (`g64`) | `packer/m5_artifact.py convert --nax-pretile` | *과거 검증 기록(Apple10+ 전용 전환 전):* `0.8B` 16 GiB M4 검증 완료 (`524K` `4.0×` Dynamic YaRN + `kvmem_actkv`, `78.8×` 풀 분리, `48.9×` NVMe TTFT, `3/3` NIAH). 현행 엔진은 Apple10(M5+) 전용 |
| **Qwen3 / Qwen2.5, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral** | 범용 Pure-Attention GQA + SwiGLU (Dense & MoE `2..256` 전문가, `head_dim` `64/128/256`) | `encoder/` (`BF16/FP16/FP8 → MIVFP4e`) 또는 `packer/` (`oQ3–q8`, `MXFP4`, `BF16/FP16`) | 범용 Path A 메인라인 기반 (`PureFullAttentionAdapter` GPU 검증 완료) |
| **플래그십 모델의 커뮤니티 `oQ4e` / `MXFP4` / `NVFP4`** | 예: `Jundot/Qwen3.8-27B-oQ4e-mtp`, `mlx-community/Qwen3.8-27B-mxfp4`, `RedHatAI/Qwen3.8-27B-MXFP4`, `nvidia/Qwen3.8-27B-NVFP4` | `oQ`: 직접 `packer/ convert` (`[oq_requant_forbidden]`); `MXFP4/NVFP4`: 고속 무손실/고충실도 `packer/ transcode-mivfp4` | 모두 M5 Ultra에서 `1K–256K` 프리필, `B=1/4` `0-ULP` AR/MTP/DFlash2 검증 완료 |

</details>

---

## 한눈에 보는 성능

> **대화형 벤치마크 탐색기**: 독립형 제로 의존성 **[대화형 벤치마크 대시보드](../../benchmarks/dashboard.html)**(EN / 中文 + 라이트 / 다크 모드 지원, 또는 [HTMLPreview로 온라인 미리보기](https://htmlpreview.github.io/?https://github.com/scoltzero/ninfer-metal/blob/main/docs/benchmarks/dashboard.html))를 열어보세요 — 검증된 **Apple M5 Ultra (80-GPU · 256 GiB)** 3-엔진 × 3-모델 × 4-워크로드 원본 가중치 결과가 수록되어 있습니다*(과거 `v0.1.0` 6대 핵심 측정 결과는 대시보드 아카이브 뷰에 보존되어 있습니다)*.

### 1. 3-엔진 비교 프로토콜

모든 플래그십 모델은 동일한 물리적 **Apple M5 Ultra (80-GPU / 256 GiB)** 환경에서 **3개 최신 버전 엔진**에 걸쳐 공정하게 벤치마킹되었습니다:
1. **`oMLX` (`oQ4e`)** — 최신 [`jundot/omlx`](https://github.com/jundot/omlx)에서 `oQ4e` 실행.
2. **`Splash` (`MLX` · `GGUF` Prefill `+8%` 추정)** — 최신 [`incoai/splash`](https://github.com/incoai/splash) MLX 가중치 실측(`27B` `MXFP4`, `Flash-Next` `oQ4e`, **`Qwen4-35B-A3B`는 Splash 1.8.2 무손실 `INT8KV` + `MLX 4-bit affine g64` `mlx-community/Qwen4-35B-A3B-4bit`**), Splash 1.7.7에는 GGUF `+8%` 참고치 병기.
3. **`ninfer-metal (miv)` (`MIVFP4e`)** — 내장 SMG Rust 게이트웨이와 각 모델의 기본 추측 백엔드(`DFlash2` / `MTP`)를 갖춘 최신 `main`.

### 2. 핵심 비교 매트릭스 *(Apple M5 Ultra 실측 · 원본 가중치)*

| 모델 | 엔진 & 포맷 | Prefill `4K / 32K / 70K / 256K` (tok/s) | 코딩 & 수학 (tok/s) | 사고 체인 `temp=0.6` (`<think>` / 본문 tok/s) | Claude Code 도구 호출 + 사고 (턴 TTFT · L2/L3 적중 · 총 소요 시간) | `temp=0` 비사고 베이스라인 (AR / Spec tok/s) | 피크 UMA & 권장 동시성 디코드 |
|---|---|---|---|---|---|---|---|
| **Qwen3.8-27B** *(512K 검증 · 1M YaRN)* | `oMLX (oQ4e)` | `2,606 / 2,373 / 1,952 / 1,042` | `169.1` | `97.2 / 120.8` *(종합 101.8 · 202.9ms 지연)* | `695.8ms · 90.9% · 40.2s (11/11)` | `43.2 / 123.3` | `86.58 GiB · 55.5 (37.2/s)` |
| | `Splash (MXFP4 + DF2)` | `2,145 / 1,967 / 1,702 / 1,006` | `238.8` | `145.2 / `**`194.8`** *(종합 160.1 · 48.8ms 지연)* | `560.5ms · 90.9% · 38.9s (11/11)` | `— / 291.4†` | `98.23 GiB · 56.8 (73.0/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`2,868 / 2,907 / 2,839 / 2,600`** *(512K: 2,575)* | **`255.6`** | **`156.7`** / `192.9` (**`171.0` 종합** · **`42.6ms` 지연**) | **`462.8ms` · 90.9% · `38.5s` (11/11)** | **`60.0`** / `202.3†` | **`66.31 GiB` · `292.5` (`78.8/s`)** |
| **Qwen3.8-Flash-Next** | `oMLX (oQ4e)` | `5,861 / `**`6,360`**` / `**`6,209`**` / 5,668` | `165.8` | `137.1 / 151.9` *(종합 144.0 · 349.9ms 지연)* | `356.4ms · 90.9% · 26.9s (11/11)` | `105.4 / 150.6` | `141.97 GiB · 79.4 (32.8/s)` |
| | `Splash (oQ4e + DF2)` | `5,417 / 4,794 / 4,567 / 4,222` | **`252.8`** | `150.1 / 182.3` *(종합 161.7 · **`36.3ms`** 지연)* | **`261.4ms` · 90.9%** · `26.5s (11/11)` | `— / `**`181.9`** | **`135.85 GiB`** · `112.9 (69.3/s)` |
| | **`miv (MIVFP4e + DF2)`** | **`6,102`**` / 6,236 / 6,068 / `**`5,740`** | `245.5` | **`160.6 / 192.4` (`171.2` 종합** · `38.2ms` 지연) | `277.9ms · 90.9% · `**`22.3s`**` (11/11)` | **`125.7`** / `174.6` | `141.63 GiB · `**`272.2` (`70.7/s`)** |
| **Qwen4-35B-A3B** | `oMLX (oQ4e)` | `10,871 / 11,250 / 10,886 / 9,624` | `231.1` | `202.1 / 207.1` *(종합 204.0 · 361.3ms 지연)* | `214.4ms · 90.9% · 19.8s (10/11)` | `181.8 / 222.3` | `69.97 GiB · 92.6 (41.9/s)` |
| | `Splash 1.8.2 (af4g64 + DF2, INT8KV)` | `10,261 / 9,506 / — / 8,142` | `403.9` | `298.3 / 299.0` *(종합 294.2 · 22.0ms 갭)* | `161.7ms · 90.9% · 19.0s (8/11)` | `— / 356.2` | `49.96 GiB · 218.0 (128.9/s)` |
| | **`miv (MIVFP4e + DF2-Q8 v1/v2)`** | **`12,251 / 11,527 / 10,903 / 10,151`** | **`418.4` (`v1`)** | **`289.5 / 292.7` (`291.8` 종합 · `14.8ms` 갭, `v2`)** | **`169.6ms` · `90.9%` · `11.4s` (`11/11`, `v2`)** | **`204.4 / 587.5` (`v1`)** | **`52.04 GiB` · `572.6` (`149.5/s`, `v1`)** |

> `†` **W4 자유 연속 생성 이봉 분포 주석 (`Qwen3.8-27B`)**: `bench_3way_showcase.py`의 무작위 `uuid4` 프리픽스가 포함된 4개 샘플 W4 프롬프트는 원문 복사(`~374–409 tok/s`)와 신규 생성(`~180–215 tok/s`) 사이로 분기됩니다(`miv` Stage 9 WI9.6은 1 복사/3 신규 = `202.3 tok/s`, Splash는 2 복사/2 신규 = `291.4 tok/s`). 분기가 없는 통제된 `W4_SPLIT` 프롬프트에서는 원본 `Qwen3.8-27B` `miv`가 16K 신규에서 **`215.7 tok/s`**(Splash의 `215.1` 상회), 4K 신규에서 **`233.7 tok/s`**, 복사에서 **`351.4–385.3 tok/s`**를 달성합니다(`Qwen3.8-27B` 콜드 프리필은 `W4A8 + Sage2 + MInference`를 사용해 512K에서 `2,575 tok/s`에 도달하며, `Qwen4-35B-A3B` Stage 9C는 자동 상주 PLE와 함께 무손실 `ExactNax + u4_nax4sg` + `qwen4_up_mix_a8` + `DFlash2-Q8 v1/v2`를 실행합니다).

> **피크 UMA 및 PLE 상주 기준 안내 (`Qwen3.8-Flash-Next` & `Qwen4-35B-A3B`)**: 세 엔진(`miv`, `oMLX`, `Splash`) 모두 SSD 오프로드 없이 **PLE / Engram 전체 상주(`resident`) 모드**에서 동일한 XNU `proc_pid_rusage` (`ri_phys_footprint`) 프로세스 트리 샘플링으로 측정되었습니다:
> - **동적 KV Slab (`Qwen4-35B-A3B`) vs 사전 할당 (`Flash-Next`)**: `Qwen4-35B-A3B`는 Stage 6D 동적 KV Slab과 지연 슬롯 할당을 통해 PLE 상주 시에도 단일 스트림 **`41.1–47.2 GiB`**, `B=4` 피크 **`52.04 GiB`**로 `oMLX`(`69.97 GiB`)와 `Splash 1.8.2 INT8KV`(`49.96 GiB` / `ex 56.38 GiB`)보다 낮습니다. `Qwen3.8-Flash-Next`는 시작 시 고정 풀을 사전 할당하므로(`≤512`에서 `122.43` vs `101.87 / 102.87 GiB`), `256K`까지 증가폭이 `+12.6 GiB`에 불과합니다(`oMLX`는 `+39.1 GiB`).
> - **선택적 SSD PLE 오프로드 및 `P3v2` `q6` 참고**: 표에 기재된 `Qwen3.8-Flash-Next`의 `miv` `141.63 GiB`는 Stage 5c `MIVFP4e-P3`(`29.80 GiB` `q4` 상주 PLE) 실측치이며, 최신 3-파일 `P3v2` 기본 `q6` Engram(`41.72 GiB`)을 상주 상태로 둘 경우 피크가 약 `+12 GiB` 높아집니다. 반면 `--ple-residency mmap`(**SSD Offload**)을 켜면 GPU PLE 상주가 `0 B`로 줄어들어 웜 디코드 속도 저하 거의 없이 `Flash-Next`에서 `~29.9 / 41.8 GiB`(`mmap` 스팟 측정 피크 약 `~91.8 GiB`) 또는 `Qwen4-35B-A3B`에서 `~12.0 / 16.8 GiB`의 UMA를 절약할 수 있습니다.

### 3. `Qwen4-35B-A3B`: 무손실 `miv` Stage 9C vs `Splash 1.8.2` (무손실 KV / 손실 풀스피드)

> **seeded AL 기준 워크로드별 선택 (100% 무손실 `Passkey 9/9`)**: **Thinking ON (`B=1`) → `v2` (`ThinkDistill-Q8`)**, **Thinking OFF (`W1/W4`) 및 `B≥2` 동시성 → `v1` (`incoai-Q8`)**. 참고: `2× Cold T=0` 동일 SHA-256은 **동일 드래프트 내** 보장입니다(드래프트 간에는 검증 폭 차이로 BF16 타이브레이크가 달라질 수 있음).

| 항목 | MIV · `v1` (`incoai-Q8`) | MIV · `v2` (`ThinkDistill-Q8`) | Splash 1.8.2 무손실 KV<br>(`af4g64 + INT8KV`) | Splash 1.8.2 풀스피드 손실<br>(`nvfp4 + ResPLE + A8`) | 결론 |
| --- | --- | --- | --- | --- | --- |
| 정밀도 / Passkey | `Passkey 9/9` (`KL==0`; 동일 드래프트 `2×T=0` 일치) | `Passkey 9/9` (`KL==0`; 동일 드래프트 `2×T=0` 일치) | `Passkey 9/9` | `Passkey 8/9` | 100% 무손실 (드래프트 간 SHA 분기 가능) |
| **`W1_SEEDED AL` (주 지표)** | **`4.5823` (`+4.8%`, 권장)** | `4.3718` | `—` | `—` | **`v1` 승 (`+4.8% AL`)** |
| `W1` 코딩 & 수학 (tok/s) | `418.4` (ABAB) / `441.3` (seeded) | `428.4` (`med 442.5`) | `403.9` (`767.3ms`) | `427.0` (`679.9ms`) | 모두 무손실 Splash 상회; AL 기준 `v1` |
| **`W2_SEEDED AL` (주 지표)** | `2.9008` | **`3.0274` (`+4.4%`, 권장)** | `—` | `—` | **`v2` 승 (`+4.4% AL`)** |
| `W2` Thinking / `w2_extra` | `ovr 297.4 / ex 281.7` | `ovr 285.7–297.9 / ex 290.9 (th 288.3)` | `th 298.3 / ex 288.1` | `th 288.9 / ex 325.6` | `v2` 무손실 Splash와 동등 |
| `W3` Claude Code 도구 | `11.30 s` (`11/11`) | `11.35 s` (`11/11`, `p50 169.6ms`) | `19.0 s` (`8/11`) | `15.8 s` (`10/11`) | 동등; `1.39×–1.67×` 빠름, 유일 `11/11` |
| **`W4 (T=0) AL` (주 지표)** | **`6.1021` (`+37.3%`, 권장)** | `4.4435` | `—` | `—` | **`v1` 승 (3라운드 무잡음 `+37.3%`)** |
| `W4` `T=0` 결정론 / 복사 | **`587.5 tok/s`** (3라운드 중앙값) | `466.6 tok/s` (3라운드 중앙값) | `356.2` (`16K 792`) | `307.4` (`16K 754`) | `v1` Splash 대비 `+65% ~ +91%` |
| **`Conc B=4` 합계 & AL** | **`572.6 tok/s` (`AL 2.6357`, `+4.7%`, 권장)** | `547.2 tok/s` (`AL 2.5436`) | `218.0*` (`e2e 186.8`) | `249.3*` (`e2e 213.5`) | **`v1` 승 (`+4.7%`); Splash 대비 `2.30×–2.63×`** |
| `Prefill 4K / 64K / 256K` | `12,251 / 11,105 / 10,151` | `12,251 / 11,105 / 10,151` | `10,261 / 9,124 / 8,142` | `11,804 / 10,127 / 8,910` | 전 구간 선두, `256K` 유일 10K 돌파 |
| 상주 / 피크 `UMA` | `41.1–47.2 / B=4 52.04 GiB` | `41.1–47.2 / B=4 52.04 GiB` | `49.96 GiB` (`ex 56.38`) | `51.05 GiB` (`ex 55.88`) | 단일 스트림 더 가벼움 (`-3~-9 GiB`) |

![3-Way Cold Prefill Context Ladder](../../assets/charts/3way-prefill-ladder.svg)

![3-Way Real-World Decode Workloads](../../assets/charts/3way-harness-decode.svg)

![Claude Code Multi-Turn TTFT & Recommended Concurrency Pure Decode](../../assets/charts/3way-claudecode-concurrency.svg)

### 4. 표준화된 측정 차원

- **Prefill 컨텍스트 래더**: `≤512`, `4K`, `16K`, `32K`, `64K`, **`70K`** *(64K 경계 초과 프로브)*, `128K`, `256K` *(기본 설정이 1M인 `Qwen3.8-27B`용 `512K / 1M` 포함)* — `TTFT (ms)`, `Prefill (tok/s)`, `Peak UMA (GiB)` 측정.
- **4가지 실전 워크로드 (Claude Code Harness)**: (W1) 코딩 & 수학 수식, (W2) 긴 사고 체인(`Thinking ON, temp=0.6`), (W3) Claude Code 멀티턴 도구 호출 + 사고(`tool_call`/`tool_result`/`cache_control`), (W4) 결정론적 베이스라인(`Thinking OFF, temp=0.0`, AR & Spec).
- **한눈에 보는 지표**: 콜드 & 멀티턴 **TTFT**(턴 간격), **L2/L3 프리픽스 적중률**, **`<think>` 대 본문 `tok/s`**, **`max_gap_ms`**, **피크 UMA(`GiB`)**, **세션 월클락 시간**, **권장 동시성 순수 디코드**(프리필 분리), **품질 게이트**(Passkey / Tool-JSON).
- **과거 `v0.1.0` & 심층 리포트**: [`docs/benchmarks/dashboard.html`](../../benchmarks/dashboard.html) · [`kv_accel_512k_1m_benchmarks.md`](../../benchmarks/kv_accel_512k_1m_benchmarks.md) · [`m5ultra_phase3_1_256k_acceptance.md`](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md).

---

## 마이크로커널 아키텍처

`ninfer-metal`은 **마케팅 모델 패밀리 이름이 아니라 연산 아키텍처와 실리콘 지오메트리에 따라** 런타임과 셰이더를 구성합니다. 동일한 네이밍 패밀리 내에서도 모델 간 계산 그래프가 근본적으로 다를 수 있으며(예: `Qwen3.6-35B`는 `GDN + GQA + 256×8 MoE`인 반면 `Qwen4-35B-A3B`는 `QSA` 희소 어텐션, `4-Stream Hyper-Connections`, `N-gram PLE` 도입), 동일한 그래프를 공유하더라도 은닉 차원, HC 랭크 또는 전문가 지오메트리가 Apple10 GPU CU 웨이브 점유율을 바꿀 때는(예: `H=2560, R=320, 512×10`의 `Qwen3.8-Flash-Next` 대 `H=2048, R=256, 256×8`의 `Qwen4-35B-A3B`) 물리적으로 격리된 Metal 커널이 필요합니다.

### 1. 연산 아키텍처 ↔ 코드 & 커널 맵

| 아키텍처 계층 | 대표 모델 | 핵심 `miv/src/` 호스트 파일 | 핵심 `miv/kernels/` 셰이더 | 주요 하드웨어 특화 |
|---|---|---|---|---|
| **공유 Metal 4 기판** | 모든 지원 모델 | `metal.mm`, `qwen_forward.cpp`, `qwen_program.cpp`, `qmv.cpp`, `w4a8_nax.h`, `actkv_manager.cpp`, `nvme_kv_tier.cpp`, `ane/` | `row_exact.metal`, `qmv_t1.metal`, `w4a8_nax.metal`, `mxfp4_nax.metal`, `affine_nax.metal`, `bf16_nax.metal`, `ane_pack_unpack.metal`, `cache_blend.metal`, `lora.metal` | `< 2 GiB` Compute ICB, 트라이스테이트 QMV/W4A16/W4A8 (`1.0×` 가중치 복사본), `<= 16 KiB` / `<= 10 KiB` SRAM & `0 B` 스필, Dual-ANE 2.0, `ActKV-Lite / KVMem / Dynamic YaRN` |
| **Arch-1: 순수 GQA + SwiGLU** *(Dense & MoE)* | Qwen2.5/3, Llama 3.x, Mistral / Mixtral | `attention.cpp`, `attention_sage2.h`, `mlp.cpp`, `moe.cpp`, `model_config.cpp` | `attention_{nax_prefill,sage2,minference,affine4,split_kv}.metal`, `mlp.metal`, `moe.metal`, `w4a8_moe_nax.metal` | `head_dim` 64/128/256, `WN=4 FP16-PV Sage2` + `MInference`, `2-SG affine4_g128` Split-KV |
| **Arch-2: 3:1 GDN + GQA 하이브리드** *(Dense & `256×8` MoE)* | **Qwen3.8-27B**, Qwen3.6, Qwen3.5 | `gdn.cpp`, `gdn_prefill.h`, `kv_arch_adapter.cpp` (`HybridGdnFullAttnAdapter`) | `gdn_layer.metal`, `gdn_chunk_nax.metal`, `gdn_replay.metal` | 모든 M5 SKU에서 테일 웨이브 제로 `9.0 KiB` `dv16_flex_c64`; FP32/FP16 GDN 상태 (BF16 금지); `uma_slab` 스냅샷 |
| **Arch-2b: 3:1 SWA-2048 + Global NoPE Dense (`H=6656, hd=128, GQA=16`)** | **Muse-Glimmer-1.5-30B** (`30.5B`) | `qwen_forward.cpp`, `dflash_forward.cpp`, `miv_muse_reasoning_parser.rs` | `attention_nax_prefill.metal` (`hd128 wm4`), `attention_affine4.metal` (`hd128`), `attention_split_kv.metal` (`r16_batched_mt4_hd128`), `rmsnorm_projection.metal` (Sandwich CenteredRMSNorm + `FWHT-64`), `target_verify_gpu.metal` (`microtree4`) | 하이브리드 KV (`39L SWA BF16 + 13L Global Affine4_g128`), 네이티브 `b=16` Tree16, `M=16` 단일 타일 `B=4 × 4-node` 무손실 마이크로 트리 |
| **Arch-3a: GDN + QSA + 4-Stream HC + PLE (`H=2560, R=320, 512×10`)** | **Qwen3.8-Flash-Next** (`180B-A6.04B`) | `qwen4_forward_ops.h`, `qwen4_index.h`, `qwen4_ple.cpp`, `moe_nax.h` | **`qwen4_hc_projection.metal`** *(전용)*, `qwen4_{hc_ple,qsa,moe11}.metal`, `moe_nax.metal` (`down_v2_r4`) | 물리 격리 `<2560, 320>` HC 커널 (`MAX_ROWS=8`, `(p.flags & 2u)` `inj_nax_v2`), `a8` 재사용 2-pass QSA 인덱서, `down_v2_r4` (640-TG), 2-슬롯 병렬 `mmap` PLE |
| **Arch-3b: GDN + QSA + 4-Stream HC + PLE (`H=2048, R=256, 256×8`)** | **Qwen4-35B-A3B** (`35B-A3B`) | `qwen4_forward_ops.h`, `qwen4_mtp_ops.h`, `qwen4_index.h`, `moe_nax.h` | **`qwen4_hc_projection_h2048.metal`** *(격리)*, `moe_nax.metal` (`down_v2_r2_bt`, `M=9..64`), `qwen4_qsa.metal` | 물리 격리 `_h2048` 80-TG HC 커널, `M<=8` 대 `M=9..64` 버킷 `moe_nax`용 정밀 `(E==256 && h==2048)` 게이트 + `0-ULP` 인라인 라우트 스케일링 + `RowExactPortableV1` 폴백 |
| **Arch-4: MLA / CSA2 + Sinkhorn HC + Engram + MIVT2.5e** | **DeepSeek-V4.1-Flash-1214** (`763B`), DeepSeek V3 / R1 *(MLA 기반)* | `deepseek_v41_backend.mm`, `deepseek_v41_mivt.mm`, `deepseek_v41_forward.cpp`, `deepseek_engram.cpp`, `kv_arch_adapter.cpp` (`MlaLatentAdapter`) | `deepseek_v41_{backend,mla_csa2,hc,engram,moe_gate}.metal`, `mivt_{moe_decode,verify_nax,wxa8_nax}.metal`, `mla_attention.metal` | `MIVT SyAv 2.5/3-bit` Trellis NAX, CED Prefill(`tail=2,541`), `FP4` CSA2 + `FP8` Radix-256/2048 인덱서, 비동기 `MTLSharedEvent` SSD Engram, 배치 3L `DSpark` MTP + `ContextCopy` |
| **Arch-S: 추측 드래프트 (`MTP` / `DFlash2`)** | `z-lab`, `RadixArk`, `incoai` `DFlash2` & Native `MTP` | `mtp_forward.cpp`, `dflash2*.cpp`, `target_verify_gpu.cpp`, `spec_controller.h` | `mtp_forward.metal`, `dflash2_program.metal`, `dflash_forward.metal`, `target_verify_gpu.metal` | 제로 리드백 GPU 검증, 8-SG `DFlash2` (`BF16` 드래프트 KV, 내장 MTP 자동 건너뜀), 업스트림 정렬 Qwen4 탭 (`L_i+1` post-PLE 대 4-stream HC 평균) |

*(전체 57개 `.metal` 셰이더 및 `miv/src/` 모듈의 파일별 전체 목록: [`docs/architecture.md`](../../architecture.md).)*

### 2. 버전 진화 (`v0.0.1` → `v0.1.0` → `v0.2.0` → `v0.2.1` → `v0.2.2` → `v0.2.3` → `v0.2.4`)

| 버전 | 아키텍처 진화 |
|---|---|
| **`v0.0.1`** | `MXFP4`/`oQ` QMV, `0-ULP` `W4A16` Verify, `< 2 GiB` Compute ICB, `affine4_g128` Split-KV, `MTP`/`DFlash2`, Provider SPI v2 데몬 지원을 통해 **Arch-2 (3:1 GDN + GQA Dense & 256×8 MoE)**를 지원하는 초기 베어메탈 Metal 4 / NAX 코어. |
| **`v0.1.0`** | 완전한 독립 제품 라인(`MIV.app` + `ninfer-metal-serve`); **Arch-1 (순수 GQA Dense/MoE)** & **Arch-4 (MLA 기반)** 일반화; 자체 **`MIVFP4/MIVFP4e`** 5단계 인코더; `174.9 TF` `W4A8` + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0; `512K/1M` `ActKV-Lite + KVMem + Dynamic YaRN`; 4계층 `<= 16 KiB` SRAM / `0 B` 스필 CI 감사. |
| **`v0.2.0`** | **`Arch-3a` (`Qwen3.8-Flash-Next`)**와 **`Arch-3b` (`Qwen4-35B-A3B`)** 간의 **엄격한 물리적 지오메트리 격리**를 적용한 **Arch-3 (GDN + QSA + 4-Stream HC + N-gram PLE)** 추가; 업스트림 정렬 이중 `DFlash2` 탭; 병렬 `mmap` PLE 스테이징; 9-Harness 호환성 & L3 표준 도구 턴 `PostDecode` 캐싱을 탑재한 내장 Rust **Shepherd Model Gateway (`smg`)**. |
| **`v0.2.1`** | **Qwen4-35B-A3B Stage 1–9**: 등조 상오목 포락선 우선순위 기반 `16-row` 하이브리드 추측 트리, `DraftAhead` GPU 테일 파이프라인(`99.83%` 가동률), `80-TG 62-GPR hc_read _r6`, Stage 6D 동적 KV Slab(단일 `41.1–47.2 GiB` UMA). **Stage 9C** 자가증류 `DFlash2-Q8-v2` 및 워크로드별 듀얼 드래프트 **`--draft-policy {v1,v2,auto}`**(`B=1` Thinking은 `v2`, 코드/비사고/`T=0`/`B≥2`는 `v1`). **`MIV.app`** Qwen4 3단 드래프트 선택기 및 플래그십 3모델 다운로드 카탈로그 추가. |
| **`v0.2.2`** | **스트리밍 슬롯 확장 및 UMA 헤드룸 브레이크**: 콜드 `B=4`/`B=8` TTFT 장벽 제거, 워커 외 점진적 슬롯 할당, Stage 6D-D KV Slab 성장 보호, `libproc` Top-3 진단, 유휴 슬롯 축소 및 `POST /v1/models/{id}/slots` 추가. **`MIV.app`**: 누락된 시작 모델 경고 건너뛰기, 3단계 다운로드 식별, 실시간 **Network Activity (`NET`)** 메뉴바 모니터 추가. |
| **`v0.2.3`** | **Apple10+(`M5` 시리즈) 전용 엔진, Qwen4-35B-A3B P4 Prefill & SSD Offload, 멀티 SKU 최적화**: Apple10+ 빠른 실패 검사(Apple9/M4 추론 경로 제거); P4 Prefill이 `≤512 → 256K` 전 구간에서 Splash 1.9.1 상회, `PleRowCache` Q4/Q6 SSD Offload(`auto` 기본), Tree16 `mmap` PLE 중첩, 지연 병렬 `B=4` 슬롯(`659–685 tok/s`), BF16 계층형 `index_scores`, Stage 4–7 KV/프리픽스 최적화; `64c Ultra / 40c Max / 20c Pro` 적응; **`Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33`** 배포. |
| **`v0.2.4`** *(현재 릴리스)* | **DeepSeek-V4.1-Flash-1214 (`763B`, 로컬 `encoder/` `MIVT2.5e`) & Muse-Glimmer-1.5-30B (`30.5B`, `MIVFP4e` + `DFlash2-MIVFP4`)**: 격리된 **Arch-4** MLA/CSA2/Sinkhorn HC/Engram/DSpark 커널 및 `S0–S6-D` 최적화 추가(`204.51 GB` 상주 + SSD Engram, CED Prefill `32K–256K 3.5K–3.7K tok/s`, `PR #6574 MTP 98.14`, 배치 `B=2/4` MTP; 로컬 `encoder/` 빌드 전용); **Arch-2b** `hd=128 GQA=16`, 공식 하이브리드 KV(`39L SWA BF16 + 13L Global Affine4_g128`), `M=16` `B=4 × 4-node` 마이크로 트리, SMG ATEM `reasoning_effort` 파서 및 `MIV.app` 다운로드/모델/양자화 스튜디오 업데이트. |

### 3. 두 가지 마이크로커널 확장 경로, 작성 규칙 & 크로스 에이전트 Skill

`ninfer-metal`은 마이크로커널을 추가하거나 발전시키는 두 가지 구조화된 방법을 지원합니다:
- **Path A — 메인라인 코어 통합 (`miv/`, GPL-3.0)**: 아키텍처 그래프, `packer/`/`encoder/` 규칙, 지오메트리 격리 `.metal` 커널을 `libomlx_m5_core_runtime`에 직접 병합 (`serve/`, `MIV.app`, KV 계층화, CI 감사를 자동 상속).
- **Path B — 병렬 사이드카 마이크로커널 (Provider SPI v2, 라이선스 무관)**: `~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/` 아래에 독립 사이드카 번들을 패키징하여 통합 UMA 중재 하에 `AF_UNIX`를 통해 `ninfer-metal-serve --providers-dir`로 `miv`와 함께 호스팅.

모든 커널 작성 표준, Apple10 실리콘 법칙, 엔드투엔드 모델 압착 루프는 통합되어 **Antigravity, Claude Code, Codex 및 모든 표준 Agent-Skills 러너**에서 바로 사용할 수 있는 **플랫폼 비종속 Agent Skill**로 패키징되었습니다(`.agents/skills/m5-silicon-squeeze`, `.claude/skills/m5-silicon-squeeze`, `.codex/skills/m5-silicon-squeeze`에 상대 심볼릭 링크로 병렬 마운트):

- **[크로스 에이전트 압착 Skill (`skills/m5-silicon-squeeze`)](../../../skills/m5-silicon-squeeze/SKILL.md)** — 엔드투엔드 Phase 0 → Stage 5 브링업, 원샷 `MIVFP4e` 인코딩, 마이크로커널 작성 계약, 루프라인 압착 워크플로.
- **[Microkernel Foundry & 작성 가이드라인](../../microkernel-foundry.md)** — Path A/B 규칙, 명시적 아키텍처+지오메트리 게이팅, 물리 격리, `// [MODEL:<Name>]` 태깅, `RowExactPortableV1` 폴백.
- **[Apple M5 시리즈 최적화 플레이북 (v3.0)](../../silicon-guides/m5-series-optimization-playbook.md)** — 18개 Apple10 하드웨어 법칙, 8-SKU 튜닝 매트릭스, UMA 어드미션 수식, 실전 실리콘 문제 해결을 위한 단일 권위 레퍼런스.
- **[코어 인증 표준 (v3.0)](../../standards/core-certification-standard.md)** — 필수 Gate 1–4 기준, 4계층 `0 B` 스필 감사, 기계 판독 가능 증거 팩.

---

## 감사의 글

### 서빙, 게이트웨이 & 모델 생태계
- **[Shepherd Model Gateway (`smg-project/smg`)](https://github.com/smg-project/smg)** *(구 SGLang Model Gateway)* — OpenAI/Anthropic API, 다중 Harness 호환성, 스트리밍 관측성을 위해 `serve/`에 내장된 고성능 Rust 모델 라우팅 게이트웨이.
- **[Qwen 팀 (`Qwen3.5 / 3.6 / 3.8 / Qwen4`)](https://github.com/QwenLM/Qwen3)** — 플래그십 M5 커널의 원동력이 된 오픈 하이브리드 선형/희소 모델 아키텍처(`GDN`, `QSA`, `4-Stream Hyper-Connections`, `N-gram PLE`) 및 베이스 가중치.
- **[Meta (`Muse-Glimmer-1.5-30B` & `-assistant`)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** — 3:1 SWA-2048 + Global NoPE Dense 아키텍처, 네이티브 `1M` 컨텍스트, ATEM 채널화 추론, 네이티브 `block_size=16` 추측 드래프트.
- **[DeepSeek (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** — 하이브리드 MLA/CSA2 희소 어텐션, 4-Stream Sinkhorn Hyper-Connections, 16M 어휘 Engram 메모리, 내장 3계층 DSpark MTP 아키텍처.
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — Apple Silicon 추론 생태계 및 `oQ` 양자화 베이스라인.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — 명시적 메모리 소유권, 결정론적 스케줄링, C++ 텍스트 유틸리티에 영감을 준 레퍼런스 네이티브 추론 엔진.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — `serve/`에서 제로 Python C++ 채팅 템플릿 렌더링을 구동하는 업스트림 `common/jinja` (`llama-jinja`).
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** & **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — 무학습 모델 수정 프레임워크 및 Apple Silicon MLX 생태계.
- **[`incoai/splash`](https://github.com/incoai/splash)** — Apple Silicon 로컬 추론 커뮤니티 영감 (응답 끝 L3 캐싱 및 Hyper-Connection 커널 벤치마킹 포함).

### 추측 디코딩 & 드래프트 생태계
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** & **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 블록 확산 추측 디코딩 아키텍처 및 Apple Silicon 드래프트 생태계.
- **[RadixArk / SpecForge](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — `Qwen4-35B-A3B-Dflash2` 컴패니언 드래프트 가중치 및 SGLang PR `#55681` post-PLE `L_i+1` 피처 탭 사양.
- **[`incoai`](https://huggingface.co/incoai)** — `Qwen3.8-Flash-Next-DFlash2` 및 `Qwen4-35B-A3B-DFlash2` 컴패니언 드래프트 가중치(Stage 9C 자체 증류 [`DFlash2-v2`](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2)의 업스트림 기반) 및 4-stream HC 평균 피처 캡처 설계.
- **Multi-Token Prediction (`MTP`)** & **위치 결합 추측 검증** — 제로 리드백 GPU 검증(`position_coupled_v1`)을 갖춘 내장 드래프트 헤드.

### 아키텍처, 양자화 & 하드웨어 공동 설계
- **Hyper-Connections (`HC`)**, **Qwen Sparse Attention (`QSA`)** & **Engram / Per-Layer Embeddings (`PLE`)** — 다중 스트림 잔차 믹싱, 희소 Top-K 어텐션 인덱싱, 토큰 인덱스 기반 레이어별 임베딩.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** & **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — 청크 단위 WY 형식 선형 어텐션 프리필 커널(`gdn_chunk_nax`) 및 단일 CB GPU UMA 상태 연속 실행.
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)**, **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** & **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — 저비트 `affine4_g128` KV 양자화 및 Split-KV 병렬 온라인 Softmax 디코딩.
- **`ActKV-Lite` / `KVMem` / `Quest` & `YaRN` (`Dynamic YaRN`)** — LRFU 축출, NEON SDOT Quest 리콜 기반 2계층 UMA ↔ NVMe 아카이빙, `512K / 1M` 컨텍스트를 위한 NTK-by-parts RoPE 확장.
- **OCP Microscaling (`MXFP4`)**, **NVIDIA `NVFP4`**, **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)**, **[`QuIP#` / `FWHT`](https://github.com/Cornell-RelaxML/quip-sharp)**, **[`AWQ`](https://github.com/mit-han-lab/llm-awq)**, **[`DuQuant`](https://github.com/Hsu1023/DuQuant)**, **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** & **`MACaQ`** — `encoder/`의 `MIVFP4` / `MIVFP4e` 파이프라인을 뒷받침하는 양자화 및 직교 회전 기반 기술.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2`](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)**, **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** & **[`LoRA`](https://arxiv.org/abs/2106.09685)** — 타일형 NAX 프리필 어텐션, `INT8` QK + `FP16` PV, Vertical-Slash 희소성, 선택적 RAG 재계산, 듀얼 모드 LoRA(`merge`/`bypass`).
