[English](../../microkernel-foundry.md) | [简体中文](../zh-CN/microkernel-foundry.md) | [繁體中文](../zh-TW/microkernel-foundry.md) | [日本語](../ja/microkernel-foundry.md) | **한국어** | [Español](../es/microkernel-foundry.md) | [Français](../fr/microkernel-foundry.md) | [Deutsch](../de/microkernel-foundry.md)

# Microkernel Foundry

`ninfer-metal`(`miv/`)은 Apple M5+에서 **Qwen3.5 / Qwen3.6 / Qwen3.8 하이브리드(3:1 GDN + GQA)** 모델뿐 아니라 **범용 순수 어텐션 GQA + SwiGLU Dense & MoE** 패밀리(Qwen2.5/Qwen3, Llama 3/3.1/3.2/3.3, Mistral/Mixtral)에 대해 베어 실리콘 Metal 4 NAX & Dual-ANE 추론을 제공합니다. **Microkernel Foundry**는 특수 연산자를 사용하는 아키텍처를 추가하려는 기여자와 코딩 에이전트에게 동일한 런타임 기반, `packer/`/`encoder/` 도구, `serve/` 프런트엔드, 캘리브레이션 스위트, 인증 파이프라인을 개방합니다.

우선 모집 대상 패밀리에는 **DeepSeek (MLA)**, **Gemma (GeGLU + Logit Softcap)**, **GLM**, **MiniMax** 및 [`scoltzero/heretic-mlx`](https://github.com/scoltzero/heretic-mlx)와 같은 특수 양자화 커뮤니티 파생 모델이 포함됩니다.

---

## 두 가지 기여 방법

### 경로 A: 메인라인 PR → 기여자 크레딧 (권장)

공유 **`libomlx_m5_core_runtime`** Metal 4 NAX 기반 위에 모델 패밀리 마이크로커널을 작성해 `miv/`에 직접 병합합니다.

**공유 기반(`miv/` + `serve/` + `packer/` + `encoder/`)이 제공하는 구성 요소:**
- Metal 4 실행 런타임 (`MetalContext`, `MTL4CommandQueue`, 이중 버퍼링 `ar_pipe_[2]`, `< 2 GiB` Compute ICB 인코더, `read_write` 배리어 리플렉션, `Dual-ANE 2.0` 코디네이터).
- 공유 페이징 KV 및 프리픽스 메모리 (`KvPagePool`, `SharedKvArenaPool`, CoW 참조 카운팅, `SharedPrefixCache`, `<think>` 앵커, `UmaCheckpointPool`, `CacheBlend`).
- 3상태 NAX 및 디코딩 프리미티브 (`mivfp4_nax`, `mxfp4_nax`, `affine_nax`, `bf16_nax`, `moe_nax`, 제로 LUT/제로 DRAM `w4a8_nax`, 병합 `SIMD QMV`, `Split-KV` / `Flash-NAX`, `Sage2 + MInference`, `gdn_chunk_nax`, 이중 모드 `LoRA`).
- `.miv` v2/v2.1 컨테이너 로더, 2계층 감지기 및 리패커([`packer/m5_artifact.py`](../../../packer/README.md)), `mivfp4`/`mivfp4e` 5단계 인코더([`encoder/m5_mivfp4_quantize.py`](../../../encoder/README.md)), `24 MHz` 하드웨어 카운터, 독립 실행형 OpenAI 서버([`serve/`](../../../serve/README.md)), `MIV.app`([`miv-app/`](../../../miv-app/README.md)), SPI v2 데몬(`mseries_backendd`).

**PR에 추가할 내용:** 대상 아키텍처의 레이어 그래프 및 설정 파서, `packer/m5_artifact.py`의 가중치 매핑 규칙, 그리고 콜드 DRAM 마이크로 프로브에서 **`>= +10%–12%`** 순이득을 입증한 아키텍처 전용 커널(예: MLA 잠재 압축/복원, GeGLU, Softcap, 슬라이딩 윈도우 싱크, 커스텀 MoE 라우터). 추가된 패밀리는 `serve/`, `MIV.app`, `oMLX-extend` 전반에서 자동으로 동작하며 [지원 모델](README.md) 표에 기여자 크레딧과 함께 등재됩니다.

### 경로 B: 병렬 사이드카 → PR 또는 Issue → 원본 저장소 출처 표기

실험적 아키텍처, 독자적 가중치 포맷, 또는 독립적인 릴리스 주기가 필요한 경우 아래 경로에 격리된 사이드카 SPI v2 번들을 배포하세요:

```text
~/Library/Application Support/oMLX/Providers/<provider_id>/versions/<vA.B.C>/
```

`supported_topologies`, `supported_model_types`, `artifact_extensions`와 번들된 `converter` 진입점(`--source <dir> --output <file> --source-repo <id>`)을 선언한 `provider.json`과 함께 원자적 `current` 심볼릭 링크를 노출하세요. PR이나 Issue를 제출하면 [`omlx-extend/registry/microkernels.json`](../../../omlx-extend/registry/microkernels.json)(`sync_microkernels.sh`)에 등록되고 [지원 모델](README.md) 목록에 원본 저장소가 링크됩니다. `oMLX-extend`와 독립 실행형 `serve/ninfer-metal-serve --providers-dir` 모두 경로 B 사이드카를 자동 검색해 통합 UMA 중재 아래 `miv`와 나란히 호스팅합니다.

**라이선스:** **경로 A** 메인라인 PR은 **[GPL-3.0](../../../LICENSE)** 하에 `miv/`로 링크되며(GPL-3.0, Apache-2.0, MIT 제출 허용), **경로 B** 병렬 사이드카는 `AF_UNIX` SPI v2로 통신하므로 원하는 모든 라이선스를 사용할 수 있습니다.

---

## 모델 패밀리 목록

| 아키텍처 패밀리 | 대표 모델 | 상태 | 경로 |
|---|---|---|---|
| **Qwen 하이브리드 (3:1 GDN + GQA)** | Qwen3.5 / 3.6 / 3.8 Dense (`0.8B–27B`) 및 MoE (`35B-A3B`, `122B-A10B`) + `DFlash2` / `MTP` | **출시 완료** (`miv/`) | 경로 A (메인라인) |
| **순수 어텐션 GQA + SwiGLU (Dense & MoE)** | Qwen2.5 / Qwen3, Llama 3 / 3.1 / 3.2 / 3.3, Mistral / Mixtral (`head_dim` 64/128/256, 선택적 QK-norm 및 출력 게이트, `2..256` 엑스퍼트) | **출시 완료** (`miv/`, `packer/ inspect-source` 검증) | 경로 A (메인라인) |
| **Multi-Head Latent Attention (MLA)** | DeepSeek V3 / R1 / V3.2 패밀리 | PR 모집 중 | 경로 A / 경로 B |
| **GeGLU / Softcap / 슬라이딩 윈도우** | Gemma 2 / 3 / 4 패밀리 | PR 모집 중 | 경로 A |
| **커스텀 MoE / 하이브리드 아키텍처** | GLM-4/5, MiniMax, Mamba-2, 커뮤니티 양자화 파생 모델(`heretic-mlx`) | PR 모집 중 | 경로 A / 경로 B |

---

## 4단계 작성 및 인증 루프

1. **대상 Mac 캘리브레이션 (`Stage B: H0 + H1`)**: `omlx_m5_probe` / `H0` DMA 스윕과 `H1` 연산자 스윕으로 $B_{\text{DRAM}}$, $C_{\text{SLC}}$, $P_{\text{NAX}}$, $I_{\text{ridge}}$를 측정하고, 모든 수용 기준을 실측 실리콘 상수로 정규화합니다.
2. **콜드 DRAM 마이크로 프로브 우선 (`~50–100`줄)**: 독립 실행형 콜드 DRAM 프로브(`working set >= 3–4 × C_SLC`, `>= 30`회 직렬 배리어 중앙값)로 벤치마크합니다. **`>= +10%–12%`** 순이득이 있는 커널만 유지하고 성능이 떨어지는 PSO는 PR 전에 삭제합니다.
3. **서브레이어 프로파일링 및 Apple10 4계층 무스필 감사**: `omlx_m5_hw_counter_probe`로 GPU 서브레이어를 프로파일링하고 `python3 scripts/verify_apple10_sram_spills.py --all`을 실행합니다(전역 TG SRAM `<= 16 KiB`, W4A8 TG SRAM `<= 10 KiB`, **AGX 레지스터 스필 `0 B`**, `MTL_SHADER_VALIDATION=1` 무오류).
4. **5개 파일 기계 판독 가능 증거 팩 제출**: `h0-capability.json`, `h1-calibration-<sku>.json`, `dim-a-f-bench.json`, `parity-report.json`(`0-ULP` + PPL + Multi-Needle NIAH), `otool-audit.txt`(Apple 시스템 프레임워크 전용 링크 + CTest 출력)를 담은 `certification-evidence/<core-id>-<version>-<sku>/`를 첨부합니다.

---

## 기여자 및 에이전트 필독 문서

- **[Silicon-Squeeze 코어 작성 스킬](../../dim-guides/qwen-mxfp4-oq4e-silicon-squeeze-skill.md)** — 코딩 에이전트에 바로 로드할 수 있는 베어 실리콘 `MTLGPUFamilyApple10+` 방법론.
- **[코어 인증 표준](../../standards/core-certification-standard.md)** — 정확한 Gate 1–4 통과 기준, Provider SPI v2 계약, Roofline 임계값, Tier 1 / Tier 2 인증 규칙.
- **[Apple M5 시리즈 최적화 플레이북](../../silicon-guides/m5-series-optimization-playbook.md)** — `32 KiB` 스레드그룹 점유율 계산, 통합 메모리 수용 방정식, Base / Pro / Max / Ultra 스케일링.
