<p align="center"><img src="../../assets/logo.png" width="140" alt="ninfer-metal" /></p>

<h1 align="center">ninfer-metal</h1>

<p align="center">
  <strong>Apple M5+ 전용 네이티브 Metal 4 NAX, Compute ICB &amp; Dual-ANE LLM 추론 스위트 (코어 코드네임 <code>miv</code>)</strong>
</p>

<p align="center">
  <a href="https://github.com/scoltzero/ninfer-metal/stargazers"><img src="https://img.shields.io/github/stars/scoltzero/ninfer-metal?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/scoltzero/ninfer-metal/releases"><img src="https://img.shields.io/github/downloads/scoltzero/ninfer-metal/total?style=flat-square" alt="GitHub Downloads" /></a>
  <a href="miv-v0.05-changelog.md"><img src="https://img.shields.io/badge/release-miv--v0.05-264742?style=flat-square" alt="Latest Release miv-v0.05" /></a>
  <img src="https://img.shields.io/badge/platform-Apple%20M5%2B%20%C2%B7%20macOS%2027%2B-18181b?style=flat-square" alt="Platform Apple M5+ macOS 27+" />
  <img src="https://img.shields.io/badge/backend-Metal%204%20NAX%20%2B%20Dual--ANE-4b6268?style=flat-square" alt="Backend Metal 4 NAX + Dual-ANE" />
  <a href="../../../LICENSE"><img src="https://img.shields.io/badge/License-GPLv3-52525b.svg?style=flat-square" alt="License GPL-3.0" /></a>
</p>

<div align="center">

[English](../../../README.md) | [简体中文](../zh-CN/README.md) | [繁體中文](../zh-TW/README.md) | [日本語](../ja/README.md) | **한국어** | [Español](../es/README.md) | [Français](../fr/README.md) | [Deutsch](../de/README.md)

</div>

---

**`ninfer-metal`**은 하드웨어 **Neural Accelerators (NAX)**, **Compute ICB**, **Dual-ANE**를 탑재한 Apple Silicon(`M5 / M5 Pro / M5 Max / M5 Ultra`, `MTLGPUFamilyApple10+`, `macOS 27+`) 전용 순수 C++20 / Objective-C++ / Metal 4 LLM 추론 스위트입니다.

- **Python 무의존·MLX 런타임 무의존 (`miv/` + `serve/`)**: Apple 시스템 프레임워크에만 링크된 클린 Mac용 Mach-O 바이너리(`ninfer-metal-serve`, `mseries_backendd`, `m5rt_runner`, 하드웨어 프로브)와 사전 컴파일된 Metal 4 `.metallib` 셰이더를 제공하며, Xcode·Python·Homebrew 런타임 의존성이 전혀 없습니다.
- **독립 실행형 macOS 데스크톱 앱 (`miv-app/`, 출시 완료)**: `ninfer-metal-serve`, `/` 경로의 오프라인 웹 콘솔, 모델 다운로더, oQ 및 `MIVFP4`/`MIVFP4e` 양자화 스튜디오, 샌드박스 정확도/컨텍스트 벤치마크, 원클릭 클라이언트 연결 프로필을 번들한 네이티브 SwiftUI **`MIV.app`**으로, oMLX나 Python 설치 없이 독립적으로 빌드하고 실행할 수 있습니다.
- **독립 실행형 OpenAI 서버 (`serve/`)**: 단일 C++20 바이너리(`ninfer-metal-serve`)로 인프로세스 `miv`와 병렬 경로 B SPI v2 마이크로커널을 하나의 HTTP/SSE 포트(`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`)에서 호스팅하며, C++ BPE 토크나이저, Jinja 채팅 템플릿, `<think>` `reasoning_content` 분리, Qwen XML/JSON `<tool_call>` 파싱을 내장합니다.
- **단일 사본 3상태 NAX 엔진 & `256K` 프리필 스택**: 오프라인 `.miv` v2/v2.1 프리타일링을 통해 단일 상주 가중치 사본(`1.0×`)에서 `M=1..2` 병합 `SIMD QMV`, `M=4..16` `0-ULP` `W4A16` 투기적 검증(`Native MTP` / `DFlash2`), `M>=32` `INT8×INT8` `W4A8` NAX 프리필(`150–167 TF`, `0 B` 스필) + `Sage2` + `MInference` + `CacheBlend` + Dual-ANE 2.0을 구동하며, `affine4_g128` KV 캐시, `<think>` 인식 롤링 UMA 프리픽스 재사용, 이중 모드 LoRA(`merge`/`bypass`)를 지원합니다.
- **드롭인 `oMLX-extend` 공존 (`omlx-extend/` + `omlx/`)**: 업스트림 `jundot/omlx`(`v0.8.4`)를 `AF_UNIX` Provider SPI v2 사이드카 기반 **`miv Core Backend`**로 확장합니다. 변환된 `.miv` 모델은 O(1)으로 자동 라우팅되며, 미변환 모델은 Stock MLX에서 그대로 실행되고 사이드카와 MLX 모델은 단일 메모리 예산 아래 UMA를 공유합니다.

### 저장소 구조 (6개 독립 산출물)

| 디렉터리 | 산출물 | 역할 |
|---|---|---|
| [`miv/`](../../../miv/) | **MIV 코어** | 순수 C++20 / ObjC++ / Metal 4 NAX & Dual-ANE 런타임(`libomlx_m5_core_runtime.a`), `.metallib` 커널, `mseries_backendd` SPI v2 데몬, `m5rt_runner` |
| [`serve/`](../../../serve/) | **독립 실행형 서버** | 네이티브 C++20 OpenAI HTTP/SSE 서버(`ninfer-metal-serve`), 내장 웹 UI(`/`), 공유 `ninfer-metal.toml`, 원클릭 `start_ninfer_serve.sh` |
| [`packer/`](../../../packer/) | **아티팩트 패커 및 감지기** | `.miv` v2/v2.1 컨테이너 패커, 오프라인 NAX 레인/타일 리패커, `< 5 ms` 2계층 소스 호환성 감지기(`m5_artifact.py`) |
| [`encoder/`](../../../encoder/) | **MIVFP4 / MIVFP4e 인코더** | 하드웨어 공동 설계 5단계 오프라인 양자화기(SpinQuant + AWQ + FWHT-64 + GPTQ/LDLQ + Simulated-A8 MACaQ) 및 무손실 `MXFP4`/`NVFP4` 트랜스코더(`m5_mivfp4_quantize.py`) |
| [`miv-app/`](../../../miv-app/) | **MIV 데스크톱 앱** | `ninfer-metal-serve`, 모델 도구, 양자화 스튜디오, 평가 벤치마크를 번들한 독립 실행형 SwiftUI macOS 애플리케이션(`MIV.app`) |
| [`omlx-extend/`](../../../omlx-extend/) | **oMLX-extend 앱 레이어** | 경량 Provider SPI v2 오버레이, 업스트림 `jundot/omlx`(`omlx/`) 3-way 동기화 스크립트, DMG 패키저, 마이크로커널 레지스트리 |

---

## 성능 요약

![단일 스트림 디코딩 및 0-ULP 투기적 디코딩 가속](../../assets/charts/decode-speedup.svg)

![1K에서 256K 콜드 프리필 처리량 및 256K TTFT 가속](../../assets/charts/prefill-scaling.svg)

![다중 사용자 동시성 확장 합산 처리량](../../assets/charts/concurrency-scaling.svg)

실제 Apple M5 Ultra(`80-GPU / 256 GiB` 및 `64-GPU / 96 GiB`)의 격리된 클린 서브프로세스에서 측정했습니다:
- **디코딩 및 `0-ULP` 투기적 디코딩**: `Qwen3.8-27B`는 **`186.74 tok/s`**(`DFlash2`, AR 대비 `2.89×`)와 **`140.48 tok/s`**(`Native MTP`, 기본 oMLX 대비 `+36.0%`)를 달성합니다. `Qwen3.6-35B-A3B`는 순수 AR **`216.44 tok/s`**(`+23.7%`), `B=8`에서 **`846.29 tok/s`**(`+52.6%`)에 도달하며, `27B` `B=4` `DFlash2`는 **`500.57 tok/s`**(oMLX 대비 `3.37×–3.83×`)를 기록합니다.
- **`1K–256K` 콜드 프리필 (Phase 3.1)**: `W4A8 + Sage2 + MInference` 조합으로 `32K`에서 **`2,832 tok/s`**(`oQ4e`) / **`2,715 tok/s`**(`MXFP4`)를 유지하며, **`256K` 콜드 프리필을 `106.7 s`(`2,457 tok/s`) / `110.5 s`(`2,371 tok/s`) 만에 완료**합니다 — `v0.03 BF16` 대비 **`3.20×–3.26×`** 빠르며, **`192/192` (`100%`) Multi-Needle NIAH**와 감사 대상 PSO `2,656`개 전체 `0 B` 레지스터 스필을 달성했습니다.
- 5종 차트 전체(`64K` 안정성 및 멀티턴 롤링 UMA 메모리 평탄화 포함)와 전체 하드웨어 측정표는 **[`miv-v0.05` 릴리스 노트](miv-v0.05-changelog.md)** 및 **[Phase 3.1 `1K–256K` 수용 매트릭스](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)**에서 확인할 수 있습니다.

---

## 지원 모델, 패커, 인코더 및 마이크로커널

### 1. 패커 및 호환성 감지기 ([`packer/m5_artifact.py`](../../../packer/README.md))

체크포인트를 패킹하거나 로드하기 전에 내장된 **O(1) 2계층 호환성 감지기**(`inspect-source`, `< 5 ms`, 가중치를 읽지 않는 헤더 전용 검사)가 모델 지원 여부와 사유를 즉시 알려줍니다:
- **Layer 1 (그래프 기능 게이트)**: 토폴로지, `head_dim`, GDN / GQA 파라미터, MoE 기하 구조, 선택적 `q_norm`/`k_norm`, 선택적 어텐션 출력 게이트, 공유(tied) `lm_head`를 검증합니다.
- **Layer 2 (텐서별 리팩 플래너)**: 모든 가중치 텐서의 양자화 포맷을 검사하고, 비텍스트 VLM 타워(`visual.*`, `vision_tower.*`, `audio_tower.*` 등)를 자동 제거하며, 미지원 방식(예: AWQ/GPTQ `.qweight` 또는 MLA)에 대해 정확한 `blocker_code` 진단을 출력합니다.

| 소스 가중치 계열 | 지원 포맷 | 패킹된 `.miv` v2/v2.1 NAX 레이아웃 | 비고 |
|---|---|---|---|
| **`oQ` Affine 시리즈** | `q3`, `q4`, `q5`, `q6`, `q8` (`g64` / `g128`, 혼합 `oQ4e` 및 `affine8` 포함) | `oq_nax_lane_g64_v2` / `oq_nax_lane_g128_v2` (`oq_nax_tiled_g64_v1` 호환) | 무복사 NAX 레인 레이아웃; 네이티브 `161–167 TF` `W4A8` 프리필 + 정확도 손실 없는 `W4A16` 디코딩 |
| **`MXFP4` 시리즈** | MLX `MXFP4` 및 `compressed-tensors` `mxfp4-pack-quantized` (`E2M1 × UE8M0`, `g32`) | `mx_nax_tiled_bk128_v1` (또는 `mivfp4_e2m1`로 무손실 트랜스코드) | 네이티브 `150–155 TF` `W4A8` 프리필 + `0-ULP` 디코딩; 레이어별 `MXFP4 + affine8` 혼합 모델 지원 |
| **전정밀도 (Full Precision)** | `BF16`, `FP16` (및 텐서별 `BF16`/`FP16` + 양자화 혼합) | `direct_bf16_v1` / `direct_f16_v1` | 비양자화 체크포인트 또는 `DFlash2` 드래프트 가중치를 위한 무손실 직접 패킹 |
| **네이티브 `MIVFP4` / `MIVFP4e`** | `mivfp4_e2m1_g64_s16_v1`, `mivfp4_gauss_g64_s16_v1` (`+ q8_lane_v2`) | `mivfp4_nax_lane_g64_v2` / `mivfp4_expert_nax_lane_g64_v2` | 단일 사본 `4.50 bpw` / `~4.7 bpw`, 표준 Pad-on-Pack(`K % 64 == 0`), 제로포인트 `ra` 오버헤드 `0` |
| **보조 투기적 모델** | `DFlash2DraftModel` (`BF16`), 내장 `MTP` 헤드 | 네이티브 `.miv` (`extract-mtp` / `bundle-mtp`) | 대상 체크포인트와 함께 공동 리패킹 |

### 2. 인코더 및 소스 포맷 라우팅 ([`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md))

오프라인 인코더에는 주요 가중치 포맷 전반에 최적 라우팅을 적용하는 헤더 전용 소스 분류기(`classify_mivfp4_source`)가 포함되어 있습니다:

| 소스 포맷 | 인코더 정책 | 출력 아티팩트 | 이유 |
|---|---|---|---|
| **`MXFP4` / `NVFP4`** | **무손실 / 고정밀 트랜스코드** (`transcode-mivfp4`) | `mivfp4_e2m1_g64_s16_v1` (`4.50 bpw`) | 정수 공간에서 `G=16` 서브 스케일을 직접 폴딩(`MXFP4`에서 `>99.8%` `0-ULP` 블록, `NVFP4`에서 고정밀 `g16 E4M3` 변환)하여 수 초 만에 완료 |
| **`oQ` 시리즈 (`oQ3–oQ8` / `oQ4e`)** | **2차 변환 금지** (`[oq_requant_forbidden]`) | **권장: `packer/` 네이티브 `miv` 리팩** (`oq_nax_lane_g64_v2`) | `oQ` 가중치는 이미 `miv/`에서 `161–167 TF` INT8×INT8로 네이티브 실행되므로 UI 및 기본 CLI에서 손실 4비트 재양자화를 차단합니다(메모리를 4× 적게 쓰는 보조 민감도 분석 모델로만 허용) |
| **`BF16` / `FP16` / `FP8`** | **전체 5단계 양자화 및 리팩** (또는 `packer/`를 통한 무손실 `BF16`/`FP16` 리팩) | `mivfp4` (`4.50 bpw`, `MIV_GAUSS_I8`) 또는 `mivfp4e` (`~4.7 bpw`, `+ q8_lane_v2` 혼합) | 오프라인 SpinQuant $R_1/R_2$ (`DFlash2.fc` / `MTP.fc` 동기 흡수) → AWQ/DuQuant 스무딩 → Pad-on-Pack + `FWHT-64` → GPTQ/LDLQ → Simulated-A8 `MACaQ` 순차 수행 |

### 3. `miv` 코어 지원 모델 패밀리 및 마이크로커널 목록

`miv/`는 더 이상 고정된 `model_type` 화이트리스트에 의존하지 않습니다. `packer/m5_artifact.py inspect-source`와 `QwenForward::supports_config`를 통과하는 모든 체크포인트가 Metal 4 NAX에서 네이티브로 실행됩니다:

| 모델 패밀리 / 토폴로지 | 지원 변형 및 기하 구조 | 포맷 | 모드 | 크레딧 / 출처 |
|---|---|---|---|---|
| **Qwen3.5 / 3.6 / 3.8 하이브리드 Dense** (`gdn_hybrid_gqa`) | `0.8B – 27B`, 3:1 GDN + GQA, 선택적 `Native MTP` 및 `DFlash2`, VLM 텍스트 분리 | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | 경로 A (메인라인) | `ninfer-metal` 코어 |
| **Qwen3.5 / 3.6 / 3.8 하이브리드 MoE** (`gdn_hybrid_gqa` + MoE) | `35B-A3B`, `122B-A10B` (`256×8` + 공유 엑스퍼트), `DFlash2` / `MTP` | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | 경로 A (메인라인) | `ninfer-metal` 코어 |
| **범용 순수 어텐션 GQA + SwiGLU** (`pure_gqa_swiglu`) | Dense & MoE (`2..256` 엑스퍼트, `top-1..8`, 선택적 공유 엑스퍼트); 예: **Qwen2.5 / Qwen3, Llama 3/3.1/3.2/3.3, Mistral / Mixtral** (`head_dim` `64/128/256`, 선택적 `q_norm`/`k_norm`, 선택적 `attn_output_gate`, 공유 `lm_head`) | `MIVFP4/e`, `MXFP4`, `oQ3–q8`, `BF16/FP16` | 경로 A (메인라인) | `ninfer-metal` 코어 |
| **투기적 드래프트 모델** (`dflash2_draft`, `MTP`) | `DFlash2DraftModel` (0.8B–122B Qwen3.5–3.8 생태계) 및 내장 `MTP` | `BF16`, `oQ`, `MXFP4`, `MIVFP4` | 경로 A (메인라인) | `ninfer-metal` 코어 |
| *DeepSeek MLA, Gemma (GeGLU/Softcap), GLM, MiniMax, 커스텀 라우터* | *아키텍처 전용 연산자* | *개방* | 경로 A / 경로 B | **[Microkernel Foundry 참여 →](microkernel-foundry.md)** |

기여자와 코딩 에이전트는 **[Microkernel Foundry](microkernel-foundry.md)**를 통해 이 목록을 확장할 수 있습니다(기여자 크레딧이 표기되는 경로 A 메인라인 PR, 또는 [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json)에 등록하는 경로 B 병렬 SPI v2 사이드카).

---

## 빠른 시작

### 1. `miv/` 코어 및 `serve/` 독립 실행형 서버 빌드 (MLX 무의존 / Python 무의존)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release
```

### 2. 모델 검사, 패킹 또는 인코딩

```bash
# < 5 ms 만에 호환성 검사
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json

# oQ / MXFP4 / BF16 / FP16 체크포인트를 .miv v2로 리패킹
python3 packer/m5_artifact.py convert --source /path/to/model --output /path/to/model/model.miv --source-repo org/model --nax-pretile

# 또는 BF16 / FP16 / FP8을 mivfp4e로 양자화 (또는 MXFP4 / NVFP4 트랜스코드)
python3 encoder/m5_mivfp4_quantize.py --source /path/to/bf16-or-fp8 --output-dir /path/to/out-mivfp4e --tier mivfp4e
```

### 3. `serve/`, `MIV.app` 또는 `oMLX-extend` 실행

```bash
# 원클릭 독립 실행형 OpenAI 서버 (serve/config/ninfer-metal.toml 자동 로드, 기본 포트 8080)
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# macOS용 독립 실행형 SwiftUI MIV.app
./miv-app/build-app.sh
open dist/MIV.app

# oMLX-extend SPI v2 공존 레이어 검증
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only
```

---

## 더 알아보기

| 가이드 | 주요 내용 |
|---|---|
| **[`oMLX-extend` 비주얼 가이드](omlx-extend-guide.md)** | macOS `oMLX` 5단계 스크린샷 안내: 마이크로커널 카드, 활성 엔진 배지, 자동 라우팅 / Stock MLX 전환, MTP / DFlash2 & 4비트 KVQuant, 원클릭 공유 설정 |
| **[시작하기 및 설정](getting-started.md)** | 사전 요구 사항, MLX 무의존 CMake 빌드(`miv/` + `serve/`), `packer/` 및 `encoder/` 사용법, `MIV.app` 빌드, 원클릭 `serve/scripts/start_ninfer_serve.sh`, `oMLX-extend` 사이드카 구성, `serve/config/ninfer-metal.toml`(프리필/ANE/LoRA 스위치 포함), 저수준 CLI/데몬 사용법 |
| **[아키텍처 및 공존](architecture.md)** | 6개 제품 루트 아키텍처, 3상태 Metal 4 NAX + Dual-ANE 2.0 코어(`miv/`), 독립 실행형 `serve/` + `miv-app/`, Provider SPI v2, O(1) 자동 라우팅, UMA 메모리 조정, 원자적 심볼릭 링크 핫 업데이트 |
| **[Microkernel Foundry](microkernel-foundry.md)** | 공유 Metal 4 NAX 기반과 Silicon-Squeeze 스킬 위에서 새로운 M5+ 모델 패밀리 마이크로커널(DeepSeek MLA, Gemma, GLM, MiniMax)을 추가하기 위한 기여자 및 코딩 에이전트 가이드 |
| **[릴리스 노트 (`miv-v0.05`)](miv-v0.05-changelog.md)** | Phase 3.1 `1K–256K` 프리필 차트 및 매트릭스(`256K` `3.26×`, `150–167 TF`), `mivfp4`/`mivfp4e` + Dual-ANE 2.0, `MIV.app`, 6개 제품 분리, `otool -L` / 무스필 감사 및 [`miv-v0.02`](../../releases/miv-v0.02-changelog.md) · [`miv-v0.01`](miv-v0.01-changelog.md) 기준선 |
| **[로드맵](roadmap.md)** | 예정된 마일스톤 및 설계 사양 |
| **[문서 인덱스](../../README.md)** | 전체 8개 언어 문서 미러, 하드웨어 가이드, SKU 캘리브레이션(`64-GPU` / `80-GPU`), 백엔드 사양 및 인증 표준 |

---

## 감사의 글

### 생태계, 서빙 및 투기적 디코딩 기반
- **[`jundot/omlx`](https://github.com/jundot/omlx)** — `oMLX-extend`를 통해 확장하는 업스트림 oMLX 추론 서버 및 macOS 앱.
- **[`Neroued/ninfer`](https://github.com/Neroued/ninfer)** — 명시적 메모리 소유권, 결정론적 스케줄링, C++ 텍스트 유틸리티 설계에 영감을 준 참조 네이티브 추론 엔진.
- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** — `serve/`에서 Python 없는 C++ 채팅 템플릿 렌더링을 가능하게 한 업스트림 `common/jinja`(`llama-jinja`).
- **[`z-lab/dflash`](https://github.com/z-lab/dflash)** & **[`bstnxbt/dflash-mlx`](https://github.com/bstnxbt/dflash-mlx)** — DFlash / DFlash2 블록 디퓨전 투기적 디코딩 아키텍처 및 Apple Silicon 드래프트 모델 생태계.
- **[`p-e-w/heretic`](https://github.com/p-e-w/heretic)** & **[`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)** — 업스트림 Heretic 무학습 모델 수정 프레임워크, Apple Silicon MLX 포트 및 커뮤니티 양자화 가중치.

### 디코딩 최적화 기법
- **[`KVQuant`](https://github.com/SqueezeAILab/KVQuant)** & **[`FOSCAR`](https://github.com/FutureMLS-Lab/FOSCAR)** — `miv`의 `0-ULP` `affine4_g128` Metal 4 NAX 커널의 토대가 된 저비트 KV 캐시 양자화 및 어파인 폴딩 디코드 어텐션.
- **[`FlashDecoding`](https://github.com/Dao-AILab/flash-attention)** — `2K`에서 `64K+` 컨텍스트까지 평탄한 디코딩 처리량을 유지하는 Split-KV 병렬 온라인 소프트맥스 리덕션.
- **Multi-Token Prediction (`MTP`)** & **위치 결합 투기적 검증 (Position-Coupled Speculative Verification)** — 제로 리드백 GPU 검증(`position_coupled_v1`)과 `<think>` 인식 롤링 UMA 프리픽스 재사용을 결합한 내장 드래프트 헤드.
- **[`LoRA`](https://arxiv.org/abs/2106.09685)** (HF PEFT & `mlx-lm`) — 로드 시점 NAX 타일 융합(`merge`)과 런타임 `BF16` 로우랭크 핫스왑(`bypass`)의 이중 모드 지원.

### 프리필, 양자화 및 하드웨어 공동 설계 기법
- **OCP Microscaling (`MXFP4`)** & **NVIDIA `NVFP4`** — Apple10 NAX에서 네이티브 가속되며 `mivfp4_e2m1`로 무손실 트랜스코드되는 4비트 `E2M1` 마이크로스케일링 가중치 포맷.
- **[`SpinQuant`](https://github.com/facebookresearch/SpinQuant)** & **[`QuIP#` / Fast Walsh-Hadamard Transform (`FWHT`)](https://github.com/Cornell-RelaxML/quip-sharp)** — `INT8×INT8` `W4A8` 프리필을 위해 활성화 이상치를 억제하는 오프라인 Cayley-SGD 직교 회전($R_1 / R_2$) 및 레지스터 수준 `FWHT-64` 비간섭성 변환.
- **[`AWQ`](https://github.com/mit-han-lab/llm-awq)** & **[`DuQuant`](https://github.com/Hsu1023/DuQuant)** — 결합 프로젝션과 정규화 가중치로 오프라인 이관되는 활성화 인식 채널 스무딩.
- **[`GPTQ`](https://github.com/IST-DASLab/gptq)** / **LDLQ** & **`MACaQ`** — `encoder/`의 `mivfp4` / `mivfp4e` 파이프라인을 뒷받침하는 회전 도메인 헤시안 오차 전파 및 시뮬레이션 `INT8` 이산 좌표 보정.
- **[`FlashAttention`](https://github.com/Dao-AILab/flash-attention)**, **[`SageAttention2` (`Sage2`)](https://github.com/thu-ml/SageAttention)**, **[`MInference`](https://github.com/microsoft/MInference)** & **[`CacheBlend`](https://github.com/YaoJiayi/CacheBlend)** — 타일링된 NAX 페이징 프리필 어텐션, `INT8` QK + `FP16` PV 양자화, 동적 수직-슬래시 블록 희소성(`100%` NIAH에서 256K `3.26×` 가속), 선택적 RAG KV 재계산.
- **[`Gated DeltaNet` (`GDN`)](https://arxiv.org/abs/2412.06464)** & **[`Flash Linear Attention` (`FLA`)](https://github.com/fla-org/flash-linear-attention)** — 청크 단위 WY 형식 선형 어텐션 프리필 커널(`gdn_chunk_nax`) 및 단일 CB GPU UMA 상태 이어쓰기.
