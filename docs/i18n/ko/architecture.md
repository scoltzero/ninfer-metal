[English](../../architecture.md) | [简体中文](../zh-CN/architecture.md) | [繁體中文](../zh-TW/architecture.md) | [日本語](../ja/architecture.md) | **한국어** | [Español](../es/architecture.md) | [Français](../fr/architecture.md) | [Deutsch](../de/architecture.md)

# 아키텍처 및 다중 모델 공존

`ninfer-metal`은 저장소를 **6개의 독립된 최상위 제품** — **`packer/`**, **`encoder/`**, **`miv/`**, **`serve/`**, **`miv-app/`**, **`omlx-extend/`**(업스트림 동기화된 `omlx/` 포함) — 으로 분리하며, 모두 단일 사본 `.miv` v2/v2.1 가중치 포맷과 하나의 순수 C++20 / Objective-C++ / Metal 4 NAX & Dual-ANE 런타임(`miv/`, `libomlx_m5_core_runtime.a`)으로 수렴합니다.

---

## 시스템 토폴로지 (6개 제품 및 이중 모드 호스팅)

```mermaid
flowchart LR
    subgraph Prep["오프라인 가중치 도구 (Python)"]
        Packer["packer/m5_artifact.py<br/>2계층 감지기 · NAX 프리타일<br/>MXFP4/NVFP4 무손실 트랜스코드"]
        Encoder["encoder/m5_mivfp4_quantize.py<br/>SpinQuant · AWQ · FWHT-64<br/>GPTQ/LDLQ · Sim-A8 MACaQ"]
    end

    subgraph Desktop["독립 실행형 데스크톱 (miv-app/)"]
        MivApp["MIV.app (SwiftUI macOS)<br/>번들 코어 · 양자화 스튜디오 · 평가"]
    end

    subgraph ServeHost["독립 실행형 서버 (serve/)"]
        Serve["ninfer-metal-serve (C++20)<br/>HTTP/SSE · 웹 UI (/) · BPE · Jinja<br/>&lt;think&gt; &amp; &lt;tool_call&gt; 파서"]
        MultiHost["MultiModelHost + ProviderRegistry<br/>O(1) 라우팅 · UMA 상한 · gpu_contended"]
        InProc["LocalEngineBackend (inproc)"]
        UdsClient["UdsSidecarBackend (SPI v2)"]
    end

    subgraph Host["oMLX-extend (omlx-extend/ + omlx/ v0.8.4)"]
        Router["O(1) 자동 라우터<br/>detect_adapted()"]
        Stock["Stock oMLX MLX<br/>(미변환 모델 무변경 유지)"]
        Enforcer["ProcessMemoryEnforcer<br/>&amp; EnginePool"]
    end

    subgraph Core["MIV 코어 (miv/ · MLX 무의존 · Python 무의존)"]
        Daemon["mseries_backendd<br/>AF_UNIX NDJSON RPC v2"]
        Runtime["libomlx_m5_core_runtime.a<br/>3상태 NAX/QMV · Dual-ANE 2.0<br/>Sage2+MInf · CacheBlend · LoRA"]
    end

    subgraph PathB["경로 B 마이크로커널 (Providers/*/current/provider.json)"]
        SidecarB["외부 SPI v2 데몬<br/>(MLA / Gemma / 커스텀 코어)"]
    end

    Packer -- ".miv v2/v2.1" --> Runtime
    Encoder -- "mivfp4 / mivfp4e" --> Packer
    MivApp -- "HTTP/SSE + 로컬 도구" --> Serve
    Serve --> MultiHost
    MultiHost --> InProc --> Runtime
    MultiHost --> UdsClient -- "AF_UNIX SPI v2" --> SidecarB
    Router -- ".miv 없음" --> Stock
    Router -- ".miv / 자동 리팩" --> Daemon --> Runtime
    Router -- "경로 B 매니페스트" --> SidecarB
    Enforcer -- "memory_budget / trim_cache / hints" --> Daemon
    Enforcer --> SidecarB
```

---

## 1. 오프라인 가중치 파이프라인 (`packer/` + `encoder/`)

- **`packer/m5_artifact.py`**는 `< 5 ms` 헤더 전용 **2계층 호환성 감지기**(`inspect-source`), VLM 비텍스트 텐서 제거, 단일 사본 NAX 레인/타일 패킹(`oq_nax_lane_g64_v2`, `mx_nax_tiled_bk128_v1`, `mivfp4_nax_lane_g64_v2`, `direct_bf16_v1` / `direct_f16_v1`), `DFlash2` / `MTP` 번들링, 고속 무손실 `MXFP4` / `NVFP4` → `mivfp4_e2m1` 트랜스코딩을 구현합니다.
- **`encoder/m5_mivfp4_quantize.py`**는 `BF16` / `FP16` / `FP8` 체크포인트를 `mivfp4`(`4.50 bpw`, `MIV_GAUSS_I8`) 또는 `mivfp4e`(`~4.7 bpw`, 민감 레이어는 `oq_affine_q8_g64_bf16_v1` 유지)로 변환하는 하드웨어 공동 설계 오프라인 양자화를 수행합니다: SpinQuant $R_1/R_2$(`DFlash2.fc` / `MTP.fc`에 대한 동기 직교 흡수 포함) → AWQ/DuQuant 스무딩 → 표준 Pad-on-Pack(`K % 64 == 0`) + `FWHT-64` → 회전 도메인 GPTQ/LDLQ → Simulated-A8 `MACaQ`. 기존 `oQ` 체크포인트는 `[oq_requant_forbidden]`으로 명시적으로 보호되어 `packer/`를 통해 네이티브 `oq_nax_lane_g64_v2`로 무손실 리패킹됩니다.

---

## 2. 3상태 Metal 4 NAX & Dual-ANE 2.0 코어 (`miv/`)

`mmap`으로 상주하는 단일 `.miv` 가중치 파일 하나가 **런타임 리타일링 없이(`1.0×` 메모리 점유)** 그리고 **`0 B` 레지스터 스필**(3 TG/코어 유지를 위한 W4A8 커널 `<= 10 KiB` TG SRAM) 조건으로 Apple M5 Ultra의 세 가지 하드웨어 실행 영역을 모두 처리합니다:

1. **순수 디코딩 (`M = 1..2`, 대역폭 바운드 `992 GB/s`)**: `pi64` / lane-v2 평면을 직접 읽는 병합 `uint4` `SIMD QMV`(`pretiled_qmv_*_t1/m2`)에 융합 RMSNorm과 2단계 GPU Argmax를 결합합니다.
2. **투기적 검증 및 소형 배치 (`M = 4..16`)**: `BM=8` `W4A16` NAX(`SK=8`)가 `T=1` 디코딩과의 엄격한 **`0-ULP` 일치** 하에서 `Native MTP` 및 `DFlash2`(8-SIMDgroup 드래프트 어텐션 및 `retain_frontier` 링 KV 재사용 포함)를 처리합니다.
3. **프리필 및 대형 배치 (`M >= 32`, 연산 바운드)**:
   - **제로 LUT / 제로 DRAM `INT8×INT8` `W4A8` NAX** (M5 Ultra 실측 서브레이어 `150–167 TF`, `0 B` 스필): 제로 평균 `mivfp4`는 활성화 합 `ra` 버퍼를 완전히 제거하며(`8.50 KiB` SRAM), `128t BM=64 SWI8` Mode B는 Gate+Up+SwiGLU+FWHT-64+A8을 융합하여 중간 활성화를 DRAM에 기록하지 않습니다.
   - **어텐션 및 컨텍스트 스택**: `2-SG NAX Split-KV`(`0-ULP` `affine4_g128`, `0.5625 B/val`), `Sage2`(`INT8` QK + `FP16` PV), `MInference` 동적 블록 희소성(256K `3.26×` 가속, `100%` NIAH), `CacheBlend` 선택적 RAG 재계산, `gdn_chunk_nax` WY 형식 선형 어텐션.
   - **Dual-ANE 2.0 공동 실행 (`ane_dual_offload.mm`)**: 무변환 추출(비-FWHT `mivfp4`에서의 `0-ULP` 직접 대칭 `G=64 INT8` 포함), `skip_ra` 제로 평균 언팩, 80코어 웨이브 정렬 분할(`17,408 -> 15,360 GPU + 2,048 Dual-ANE`), Dense에서의 교차 단계 비동기 `gdn_z` 중첩, MoE에서의 융합 `MoeSharedExpertFfn` 오프로드, 그리고 ANE가 GPU 단독 처리량보다 느려지지 않도록 보장하는 자가 캘리브레이션 카나리 우회(`ane_cal_v3_p31`).
   - **메모리, 프리픽스 재사용 및 LoRA**: 이중 버퍼링 `ar_pipe_[2]`를 갖춘 `< 2 GiB` 안전 Compute ICB, `QwenUmaContinuation` 단일 CB GDN 상태 스냅샷(`0.22–1.62 ms`), `<think>` 인식 디코딩 전 롤링 UMA 앵커(10턴 동안 `+0.02 MB`), 이중 모드 PEFT/`mlx-lm` LoRA(`merge` + `bypass` 핫스왑), 엄격한 SKU별 캘리브레이션 프로필(`64-GPU` / `80-GPU`).

---

## 3. 독립 실행형 서버 (`serve/`) 및 데스크톱 앱 (`miv-app/`)

- **`serve/ninfer-metal-serve`**: 단일 C++20 Mach-O 바이너리(`cpp-httplib`, `tomlplusplus`, `utf8proc` BPE 토크나이저, `llama-jinja` 템플릿, 스트리밍 `<think>` 및 Qwen XML/JSON `<tool_call>` 파서, `/` 경로의 내장 웹 콘솔). `ProviderRegistry` + `MultiModelHost`가 통합 UMA 상한과 `gpu_contended` 스케줄링 아래 하나의 HTTP 포트(기본 `8080`)에서 인프로세스 `miv`와 외부 경로 B SPI v2 데몬을 함께 실행합니다.
- **`miv-app/` (`MIV.app`)**: `ninfer-metal-serve`, 컴파일된 `.metallib` 셰이더, 이식 가능한 Python 모델 도구(HF/ModelScope 다운로드, oQ + `MIVFP4`/`MIVFP4e` 양자화 스튜디오, 16종 스위트 샌드박스 벤치마크), 서버 텔레메트리를 하나의 자립형 `.app` 번들로 패키징한 독립 실행형 SwiftUI macOS 앱입니다.

---

## 4. `oMLX-extend` Provider SPI v2 및 UMA 공존 (`omlx-extend/` + `omlx/`)

- **O(1) 자동 라우팅**: `detect_adapted(model_dir)`는 서브프로세스를 생성하지 않고 `< 1 ms` 만에 `.miv` / `.omlxm5` 아티팩트(또는 자동 리팩 가능 체크포인트)를 검사합니다. 미변환 모델은 100% Stock MLX에 유지되며, 변환된 모델도 언제든 `external_engine: "stock"`으로 Stock MLX로 되돌릴 수 있습니다.
- **UMA 조정 (Protocol v2)**: `ProcessMemoryEnforcer`는 상주 `lora_buffer_bytes`를 포함한 엄격한 `memory_budget_bytes` 상한을 적용하고, 모델 축출 전에 `<= 100 ms` 내에 고정되지 않은 프리픽스 슬랩을 정리하는 `trim_cache`를 호출하며, MLX와 사이드카 모델이 동시 실행될 때 프리필 청크를 제한하도록 `set_scheduler_hint(gpu_contended=true/false)`를 전송합니다. 각 사이드카는 인스턴스 전용 `AF_UNIX` 소켓을 통해 격리된 프로세스 그룹에서 실행됩니다.
- **원자적 핫 업데이트**: 릴리스는 `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/versions/<tag>/` 아래에 나란히 압축 해제되며, oMLX의 Python 환경을 건드리지 않고 POSIX 원자적 이름 변경으로 `current` 심볼릭 링크를 교체해 활성화됩니다.

---

## 5. 모노레포 릴리스 트랙

| 트랙 | 디렉터리 | 태그 패턴 | 워크플로 |
|---|---|---|---|
| **코어 + 서버 + 도구** | `miv/`, `serve/`, `packer/`, `encoder/` | `miv-v0.05` (`<codename>-vX.YZ`) | [`.github/workflows/release-ninfer-metal.yml`](../../../.github/workflows/release-ninfer-metal.yml) |
| **oMLX-extend 호스트** | `omlx-extend/` + `omlx/` | `omlx-extend-vX.Y.Z` / `-mixN` | [`.github/workflows/sync-omlx-extend.yml`](../../../.github/workflows/sync-omlx-extend.yml) |
| **독립 실행형 데스크톱 앱** | `miv-app/` | `./miv-app/build-app.sh` | 독립 실행형 macOS `.app` 번들 |

---

## 심화 참고 자료

- [`v0.05` `mivfp4` / `mivfp4e` 및 Dual-ANE 2.0 사양](../../roadmap/v0.05-mivfp4-native-plan.md)
- [포팅 아키텍처 v2](../../backend/ninfer-m5-porting-architecture-v2.md) · [`.miv` 아티팩트 포맷 v1](../../backend/artifact-format-v1.md) · [디스패치 계약 v1](../../backend/dispatch-contract-v1.md)
- [하드웨어 및 소프트웨어 경계 v1](../../foundations/hardware-software-boundaries-v1.md) · [코어 인증 표준](../../standards/core-certification-standard.md)
