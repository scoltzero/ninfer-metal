[English](../../releases/miv-v0.05-changelog.md) | [简体中文](../zh-CN/miv-v0.05-changelog.md) | [繁體中文](../zh-TW/miv-v0.05-changelog.md) | [日本語](../ja/miv-v0.05-changelog.md) | **한국어** | [Español](../es/miv-v0.05-changelog.md) | [Français](../fr/miv-v0.05-changelog.md) | [Deutsch](../de/miv-v0.05-changelog.md)

# `ninfer-metal` `miv-v0.05` 릴리스 노트

> **코어 및 서버**: `ninfer-metal` `miv-v0.05` (`codename: miv` · `core_abi: 1` · `protocol_version: 2`)
> **독립 실행형 데스크톱**: `MIV.app` (`miv-app/`, `ninfer-metal-serve`, 모델 도구, 양자화 스튜디오, 벤치마크를 번들한 SwiftUI macOS 앱)
> **보조 호스트**: `oMLX-extend` (`jundot/omlx` `v0.8.4` 기반 `omlx-extend/`)
> **대상 플랫폼**: Apple M5 / M5 Pro / M5 Max / M5 Ultra (`MTLGPUFamilyApple10+` + Dual-ANE), macOS 27+

`miv-v0.05`는 **Phase 3.1 `1K–256K` 프리필 가속 스택**(`256K` TTFT `3.26×` 가속, 실측 NAX 서브레이어 `150–167 TF`, `0 B` 스필, `100%` Multi-Needle NIAH), **네이티브 `mivfp4` / `mivfp4e` 하드웨어 공동 설계 4비트 인코딩 및 Dual-ANE 2.0 공동 실행**, **독립 실행형 SwiftUI `MIV.app`**, **범용 순수 어텐션 GQA + MoE 지원**, 그리고 **깔끔한 6개 제품 루트 저장소 아키텍처**(`miv/`, `serve/`, `packer/`, `encoder/`, `miv-app/`, `omlx-extend/`)를 통합 제공합니다.

---

## 1. Apple M5 Ultra (`80-GPU / 256 GiB`) 실측 벤치마크

### 1.1 단일 스트림 디코딩 및 `0-ULP` 투기적 디코딩 가속

![단일 스트림 디코딩 및 0-ULP 투기적 디코딩 가속](../../assets/charts/decode-speedup.svg)

- 순수 AR은 모든 가중치 포맷에서 기본 `oMLX 0.8.0`을 앞섭니다: `Qwen3.8-27B MXFP4` **`64.63 tok/s`**(`+14.5%`), `27B oQ4e` **`54.03 tok/s`**(`+7.3%`), `Qwen3.6-35B-A3B MXFP4` **`216.44 tok/s`**(`+23.7%`).
- 투기적 디코딩은 `128/128` `0-ULP` 일치를 유지하면서 `27B` 코딩 스트림 속도를 **`186.74 tok/s`**(`DFlash2`, AR 대비 `2.89×`) 및 **`140.48 tok/s`**(`Native MTP`, oMLX MTP `103.28 tok/s` 대비 `+36.0%`)까지 끌어올립니다.

### 1.2 `1K → 256K` 콜드 프리필 가속 (Phase 3.1 실기 수용 검증)

![1K에서 256K 콜드 프리필 처리량 및 256K TTFT 가속](../../assets/charts/prefill-scaling.svg)

- **제로 LUT `B1_swar` MXFP4 + 제로 DRAM `128t BM=64 SWI8` Mode B**: 호스트 `mxfp4_lut` 바인딩과 중간 SwiGLU DRAM 트래픽(`-4.56 GiB/chunk`)을 제거해 64레이어 `T=16K` 실측 NAX 처리량을 `oQ4e` 기준 QKV **`166.9 TF`** / Mode-B SwiGLU **`161.5 TF`** / Down **`155.2 TF`**, `MXFP4` 기준 QKV **`154.5 TF`** / Mode-B SwiGLU **`150.1 TF`**(`0 B` 레지스터 스필)로 끌어올렸습니다.
- **`Qwen3.8-27B-oQ4e-mtp` (`model.v2.miv`)**: `32K`에서 **`2,831.7 tok/s`**(`11.53 s`), `256K`에서 **`106.65 s` (`2,456.8 tok/s`, `246.2 eff. TF`)**에 도달합니다 — `v0.03 BF16`(`347.23 s`) 대비 **`3.26×`** 빠르며 Peak UMA는 `23.29 GiB`입니다.
- **`Qwen3.8-27B-mxfp4` (`model.v2.miv`)**: `32K`에서 **`2,715.4 tok/s`**(`12.02 s`), `256K`에서 **`110.52 s` (`2,370.9 tok/s`)**에 도달합니다 — `v0.03 BF16`(`353.84 s`) 대비 **`3.20×`** 빠르며 Peak UMA는 `19.35 GiB`입니다.
- **정확도 및 리콜**: 모든 `1K–256K` 구간에서 동시 `10%/50%/90%` Multi-Needle NIAH **`192/192` (`100.0%`)**, 비트 단위 일치 `4K`/`16K` teacher-forced PPL, 그리고 멀티홉 `CacheBlend` RAG QA **`24/24` (`100%`)**를 달성했습니다. 전체 측정표는 [Phase 3.1 수용 매트릭스](../../benchmarks/m5ultra_phase3_1_256k_acceptance.md)를 참고하세요.

### 1.3 다중 사용자 동시성 확장 (`B/C = 1..8`)

![다중 사용자 동시성 확장 합산 처리량](../../assets/charts/concurrency-scaling.svg)

- `B=4`에서 `27B`는 `128/128 × B` `0-ULP` 일치 조건으로 **`500.57 tok/s`**(`oQ4e DFlash2`), **`496.60 tok/s`**(`MXFP4 DFlash2`), **`434.92 tok/s`**(`oQ4e MTP`)를 달성합니다 — 기본 oMLX 대비 **`2.93×–3.83×`**입니다.
- `Qwen3.6-35B-A3B`는 `B=8` 순수 AR에서 윈도우 **`846.29 tok/s`**(E2E `794.39 tok/s`)로 확장됩니다(oMLX 대비 `+52.6%`, TTFT `4.16×` 단축).

### 1.4 장문 컨텍스트 안정성 (`2K → 64K`) 및 멀티턴 롤링 UMA 재사용

![장문 컨텍스트 2K에서 64K 디코딩 안정성 및 affine4_g128 UMA 점유량](../../assets/charts/long-context-curve.svg)

![멀티턴 단문 채팅 롤링 프리픽스 재사용 및 Turn 1에서 Turn 10 평탄 메모리](../../assets/charts/multiturn-rolling.svg)

- `affine4_g128`은 `64K` KV 캐시를 **`71.8%`** 절감(`4.00 → 1.13 GiB`)하고, 클린 `64K` Peak UMA를 **`15.69 GiB`**(oMLX 대비 `-3.44 GiB`)로 억제하며, AR `58.92 tok/s`(`2K → 64K` 하락폭 `-4.1%`) 및 실텍스트 `DFlash2` `139.70 tok/s`(`0-ULP`)를 유지합니다.
- 롤링 UMA 프리픽스 재사용(`> 92%` 적중률)과 `<think>` 인식 디코딩 전 앵커는 10턴 동안 UMA 증가량을 **`+0.02 MB`**(축출 `0`회)로 유지하며, `20K` `<think>` Turn 2+ TTFT를 `~9.7 s`에서 **`~0.25–0.30 s`**로 단축합니다.

---

## 2. `miv-v0.05`에 포함된 주요 엔지니어링 마일스톤

1. **`mivfp4` / `mivfp4e` 하드웨어 우선 인코딩 및 3상태 커널**:
   - 이중 모드 `4.50 bpw` 코드북(무손실 `MXFP4`/`NVFP4` 트랜스코딩용 `mivfp4_e2m1_g64_s16_v1`, `BF16`/`FP16`/`FP8` 대상 SpinQuant + AWQ + `FWHT-64` + GPTQ/LDLQ + Simulated-A8 `MACaQ`용 `mivfp4_gauss_g64_s16_v1`)과 민감 레이어를 `oq_affine_q8_g64_bf16_v1`로 승격하는 `mivfp4e`(`~4.7 bpw`).
   - 제로 평균 대칭 인코딩으로 활성화 합 `ra` 버퍼를 제거(`8.50 KiB` W4A8 TG SRAM)하고, 단일 `.miv` 파일에서 `M=1..2` QMV / `M=4..16` `0-ULP` `W4A16` NAX / `M>=32` `W4A8` NAX를 라우팅하며, `[oq_requant_forbidden]`으로 `oQ` 모델이 네이티브 `oq_nax_lane_g64_v2`에 유지되도록 강제합니다.
2. **Dual-ANE 2.0 공동 실행**:
   - 비-FWHT `mivfp4`용 `0-ULP` 직접 대칭 `G=64 INT8` 추출, `skip_ra` 제로 평균 언팩, 80코어 웨이브 정렬 분할(`17,408 -> 15,360 GPU + 2,048 Dual-ANE`), Dense 교차 단계 비동기 `gdn_z` 중첩, MoE 융합 `MoeSharedExpertFfn` 오프로드, `ane_cal_v3_p31` 카나리 가드, `MIV.app` 및 `oMLX-extend` 내 원클릭 **Full Speed (GPU + ANE)** 프리셋.
3. **독립 실행형 `MIV.app` (`miv-app/`) 및 6개 제품 루트 분리**:
   - `ninfer-metal-serve`, 내장 웹 대시보드, 양자화 스튜디오(`oQ` + `MIVFP4`/`MIVFP4e`), 16종 스위트 벤치마크를 번들한 네이티브 SwiftUI `MIV.app` 출시.
   - 루트 저장소를 `miv/`, `serve/`, `packer/`, `encoder/`, `miv-app/`, `omlx-extend/`(업스트림 `omlx/` 병행)로 깔끔하게 분리.
4. **범용 아키텍처 지원 및 이중 모드 LoRA**:
   - `< 5 ms` `packer/m5_artifact.py inspect-source`에 기반한 범용 `pure_gqa_swiglu` Dense & MoE 실행(`head_dim` 64/128/256, `2..256` 엑스퍼트, 선택적 `q_norm`/`k_norm`, `attn_output_gate`, `shared_expert`, 공유 `lm_head`, VLM 제거).
   - 네이티브 HF PEFT 및 `mlx-lm` LoRA (`merge` 로드 시 NAX 융합 + `reload_lora`를 통한 `bypass` 런타임 `BF16` 핫스왑).

---

## 3. 검증 및 감사

- **Apple10 4계층 SRAM 및 레지스터 스필 감사**: `.metallib` 라이브러리 `15/15`, AGX 검사 PSO `2,656/2,656`(`icb=0` 및 `icb=1`), W4A8 최대 TG SRAM `10,000 B <= 10,240 B`, **`max_spill_bytes = 0 B`**, `MTL_SHADER_VALIDATION=1` 실기 스모크 PASS.
- **클린 Mac `otool -L` 감사**: 모든 바이너리(`ninfer-metal-serve`, `mseries_backendd`, `m5rt_runner`, 프로브)가 Apple 시스템 프레임워크(`CoreFoundation`, `Foundation`, `IOKit`, `Metal`)와 시스템 dylib(`libc++.1`, `libSystem.B`, `libobjc.A`)에만 엄격히 링크됨을 확인했습니다.
- **이전 릴리스**: [`miv-v0.02` 릴리스 노트](../../releases/miv-v0.02-changelog.md) · [`miv-v0.01` 릴리스 노트](miv-v0.01-changelog.md).
