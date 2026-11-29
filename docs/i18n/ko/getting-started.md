[English](../../getting-started.md) | [简体中文](../zh-CN/getting-started.md) | [繁體中文](../zh-TW/getting-started.md) | [日本語](../ja/getting-started.md) | **한국어** | [Español](../es/getting-started.md) | [Français](../fr/getting-started.md) | [Deutsch](../de/getting-started.md)

# 시작하기 및 설정

이 가이드는 MLX 무의존 `miv/` 코어와 독립 실행형 `serve/` 서버 빌드, `packer/`를 사용한 가중치 검사 및 패킹, `encoder/`를 사용한 `mivfp4`/`mivfp4e` 체크포인트 인코딩, 독립 실행형 macOS `MIV.app`(`miv-app/`) 빌드, `oMLX-extend`에 **`miv Core Backend`** 통합, `serve/config/ninfer-metal.toml` 사용자 지정, 저수준 CLI 및 데몬 바이너리 호출 방법을 다룹니다. `oMLX` macOS 앱을 사용 중이라면 5단계 스크린샷으로 구성된 **[`oMLX-extend` 비주얼 가이드](omlx-extend-guide.md)**를 참고하세요.

---

## 사전 요구 사항

| 모드 | 하드웨어 | OS 및 툴체인 |
|---|---|---|
| **런타임 (사전 빌드 번들 / `MIV.app`)** | Apple M5 / M5 Pro / M5 Max / M5 Ultra (`MTLGPUFamilyApple10+`) | `macOS 27+` (`miv/` 및 `serve/`에 Xcode, Python, MLX, Homebrew 런타임 의존성 없음) |
| **소스 빌드** | Apple Silicon (`arm64`) | `macOS 27+`, `Xcode 27+` (macOS 27 SDK), `CMake 3.27+`, `Ninja` (`miv-app/` 빌드 시 `uv` 추가 필요) |

---

## 1. `miv/` 코어 및 `serve/` 서버 빌드 (MLX 무의존 / Python 무의존)

루트 [`CMakeLists.txt`](../../../CMakeLists.txt)는 `miv/`(런타임 라이브러리, 사전 컴파일된 Metal 4 `.metallib` 셰이더, `mseries_backendd`, `m5rt_runner`, 프로브)와 `serve/`(`/` 경로에 내장 웹 UI를 포함한 `ninfer-metal-serve`)를 각각 분리된 빌드 하위 디렉터리로 깔끔하게 컴파일합니다:

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

cmake -S . -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOMLX_M5_BUILD_NAX_METALLIB=ON \
  -DOMLX_M5_BUILD_MLX_LEGACY_SMOKE=OFF \
  -DOMLX_M5_BUILD_PROBES=ON \
  -DOMLX_M5_BUILD_PYTHON=OFF
cmake --build build/release

# 독립 실행형 서버와 사이드카 데몬 모두 검증
./build/release/serve/ninfer-metal-serve --version
./build/release/miv/mseries_backendd --version

# CTest 검증 스위트 실행
ctest --test-dir build/release --output-on-failure
```

선택 사항인 `omlx_m5_native` Python 바인딩을 빌드하려면 `-DOMLX_M5_BUILD_PYTHON=ON -DPython_EXECUTABLE=<path-to-python-with-nanobind>`를 전달하세요. 개발용 프리셋은 [`CMakePresets.json`](../../../CMakePresets.json)에 정의되어 있습니다.

---

## 2. 가중치 검사, 패킹(`packer/`) 및 인코딩(`encoder/`)

### 2.1 호환성 감지기 (`packer/m5_artifact.py inspect-source`)

체크포인트를 변환하기 전에 `< 5 ms` 헤더 전용 검사를 실행하세요:

```bash
python3 packer/m5_artifact.py inspect-source --source /path/to/model --json
```

감지기는 Layer 1(그래프 토폴로지 및 기하 구조 검사)과 Layer 2(텐서별 양자화 플래너 + 비텍스트 VLM 제거)를 수행한 뒤 `"eligible": true` 또는 정확한 `blocker_code`를 반환합니다.

### 2.2 기존 체크포인트 패킹 및 프리타일링 (`packer/m5_artifact.py convert`)

`oQ` Affine(`q3–q8`, `g64/g128`), `MXFP4`(`E2M1 × UE8M0`), `BF16`/`FP16`, `DFlash2`, 내장 `MTP`를 단일 사본 `.miv` v2 컨테이너(`--nax-pretile`)로 패킹합니다:

```bash
python3 packer/m5_artifact.py convert \
  --source <model_dir> \
  --output <model_dir>/model.miv \
  --source-repo <repo_id> \
  --nax-pretile
```

### 2.3 `MXFP4` / `NVFP4` 트랜스코드 또는 `BF16` / `FP16` / `FP8` 양자화 (`encoder/`)

- **`MXFP4` / `NVFP4` → `mivfp4_e2m1` (`4.50 bpw`, 고속 무손실/고정밀 트랜스코드)**:
  ```bash
  python3 packer/m5_artifact.py transcode-mivfp4 \
    --source <mxfp4_or_nvfp4_dir> \
    --output <output_dir>/model.miv \
    --source-repo <repo_id>
  ```
- **`BF16` / `FP16` / `FP8` → `mivfp4e` (`~4.7 bpw`, 권장) 또는 `mivfp4` (`4.50 bpw`)**:
  ```bash
  python3 encoder/m5_mivfp4_quantize.py \
    --source <bf16_fp16_or_fp8_dir> \
    --output-dir <output_dir> \
    --tier mivfp4e \
    --preset balanced
  ```
- **`oQ` 시리즈 (`oQ3–oQ8` / `oQ4e`)**: `mivfp4`로의 2차 손실 변환은 차단되어 있습니다(`[oq_requant_forbidden]`). `packer/m5_artifact.py convert --nax-pretile`로 직접 패킹하여 `oq_nax_lane_g64_v2`에서 `161–167 TF`로 네이티브 실행하세요.

> 하위 호환용 경량 포워딩 심(shim)은 `miv/tools/m5_artifact.py`와 `miv/tools/m5_mivfp4_quantize.py`에 유지됩니다.

---

## 3. 클린 Mac 릴리스 번들

```bash
python3 miv/tools/build_m5_release.py \
  --build-dir build/release \
  --version miv-v0.05 \
  --output-dir dist \
  --allow-no-python
```

이 명령은 `dist/ninfer-metal-miv-v0.05-macos27-arm64.tar.gz`(및 `.sha256`, `provider.json`, `latest.json`)를 생성하고, `otool -L`로 모든 Mach-O 바이너리가 Apple 시스템 프레임워크에만 링크되었는지 감사한 뒤 아래 경로에 설치합니다:

```text
~/Library/Application Support/oMLX/Providers/io.ninfer.metal/
├── current -> versions/miv-v0.05/     # 핫 업데이트 및 롤백용 원자적 심볼릭 링크
└── versions/
    └── miv-v0.05/
        ├── provider.json
        ├── RELEASE-MANIFEST.json
        ├── bin/                       # ninfer-metal-serve, mseries_backendd, m5rt_runner, 프로브
        ├── config/ninfer-metal.toml   # 즉시 실행 가능한 공유 M5+ 기본 설정
        ├── scripts/start_ninfer_serve.sh
        ├── metallib/                  # 사전 컴파일된 Metal 4 .metallib 파일
        ├── calibrations/              # SKU별 격리 JSON 프로필 (64-GPU, 80-GPU)
        └── tools/                     # m5_artifact.py, m5_mivfp4_quantize.py, 실리콘 프로브
```

---

## 4. `serve/` (`ninfer-metal-serve`) 독립 실행

`ninfer-metal-serve`는 `libomlx_m5_core_runtime.a`를 직접 링크하여 OpenAI HTTP/SSE 엔드포인트와 `/` 경로의 내장 오프라인 웹 콘솔을 함께 제공하며, 인프로세스 `miv` 모델과 외부 경로 B SPI v2 마이크로커널을 하나의 포트에서 호스팅합니다.

### 원클릭 실행

```bash
# 기본 포트 8080 (oMLX의 8000과 분리), serve/config/ninfer-metal.toml 자동 로드
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B

# ./models 또는 oMLX 모델 폴더에서 첫 번째 .miv 모델 자동 선택
./serve/scripts/start_ninfer_serve.sh

# CLI에서 프리필, KV, 투기적 디코딩, LoRA 스위치 재정의
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B \
  --port 8080 \
  --max-context 262144 \
  --kv-dtype affine4_g128 \
  --prefill-linear-mode auto \
  --prefill-attention-mode sage2 \
  --prefill-sparse-minference on \
  --prefill-ane-mode auto \
  --lora /path/to/adapter --lora-mode merge
```

### 다중 마이크로커널 호스팅 (`--providers-dir` / `[[models]]`)

```bash
./build/release/serve/ninfer-metal-serve \
  --providers-dir "$HOME/Library/Application Support/oMLX/Providers" \
  --model-dir /path/to/Qwen3.8-27B \
  --model-dir /path/to/Llama-3.3-70B-Instruct \
  --memory-budget-gb 128
```

### HTTP 엔드포인트

| 엔드포인트 | 동작 |
|---|---|
| `GET /` | 내장 오프라인 MIV 웹 콘솔 |
| `GET /health` | 준비 상태 JSON (`status`, `model`, `models[]`, `gpu_contended`, `memory_budget_bytes`, `version`) |
| `GET /metrics` | Prometheus 메트릭 (전체 합계 + `model`/`provider`/`backend_mode`별 지표, UMA 및 캐시 통계) |
| `GET /v1/models`, `GET /v1/models/:id` | `max_model_len`, `provider_id`, `backend_mode`, LoRA 및 프리필 텔레메트리를 포함한 OpenAI 모델 카탈로그 |
| `POST /v1/chat/completions` | 동기 JSON + SSE 스트리밍, `<think>` `reasoning_content` 분리, Qwen XML 및 JSON `<tool_call>` 파싱, `stop`, `usage` |
| `POST /v1/completions` | 원시 텍스트 완성 (동기 JSON 및 SSE 스트리밍) |

---

## 5. 독립 실행형 `MIV.app` 빌드 및 실행 (`miv-app/`)

`miv-app/`은 `ninfer-metal-serve`, 컴파일된 `.metallib` 셰이더, 모델 다운로더, oQ + `MIVFP4`/`MIVFP4e` 양자화 스튜디오, 샌드박스 정확도/컨텍스트 벤치마크를 번들한 자립형 macOS SwiftUI 데스크톱 앱을 빌드합니다:

```bash
./miv-app/build-app.sh
open dist/MIV.app
```

**Server Settings**에서 모델 디렉터리나 공유 `ninfer-metal.toml`을 선택해 번들 코어를 실행하거나 기존 `ninfer-metal-serve` 인스턴스에 연결하세요. 모델 설정에서 원클릭 **Full Speed (GPU + ANE)** 프리셋을 선택하면 `W4A8`(`auto`) + `Sage2` + `MInference` + Dual-ANE `auto`가 즉시 활성화됩니다.

---

## 6. `oMLX-extend`와 함께 실행 (`omlx-extend/` + `omlx/`)

```bash
# 고정된 업스트림 jundot/omlx v0.8.4 대비 Provider SPI v2 패치 무결성 검증
./omlx-extend/scripts/apply_spi_patch.sh --omlx-dir ./omlx --check-only

# 3-way 병합으로 벤더링된 ./omlx를 업스트림 릴리스와 동기화
./omlx-extend/scripts/sync_omlx.sh

# 드래그 설치형 oMLX-extend macOS DMG 빌드
./omlx-extend/scripts/build_omlx_extend_dmg.sh
```

`io.ninfer.metal/current/`가 설치되면 `oMLX-extend`는 **`miv Core Backend`**(`mseries_backendd`)를 자동 검색하고, 변환된 `.miv` 모델을 O(1)으로 자동 라우팅하며, 미변환 모델은 Stock MLX에서 그대로 실행합니다. 또한 4단계 `prefill_ane_mode`, `W4A8`/`Sage2`/`MInference`/`CacheBlend`, `MIVFP4` 양자화기 탭, 원클릭 **Full Speed (GPU + ANE)** 프리셋을 UI에 제공합니다.

---

## 7. 공유 설정 (`serve/config/ninfer-metal.toml`)

독립 실행형 `ninfer-metal-serve`와 `oMLX-extend`는 모두 [`serve/config/ninfer-metal.toml`](../../../serve/config/ninfer-metal.toml)을 공유합니다(중복 방지를 위해 `omlx-extend/config/ninfer-metal.toml`에서 심볼릭 링크). 자동 탐색 우선순위는 다음과 같습니다:

1. `$NINFER_METAL_CONFIG`
2. `./ninfer-metal.toml`
3. `~/.config/ninfer-metal/ninfer-metal.toml`
4. `~/Library/Application Support/oMLX/Providers/io.ninfer.metal/current/config/ninfer-metal.toml`
5. `<exe_dir>/../config/ninfer-metal.toml`
6. `<repo_root>/serve/config/ninfer-metal.toml`

### 주요 설정 항목

| 키 | 섹션 | 값 | 설명 |
|---|---|---|---|
| `host` / `port` / `api_key` | `[server]` | `"127.0.0.1"`, `8080`, `""` | 독립 실행형 HTTP/SSE 서버 설정 (AF_UNIX 사이드카 모드에서는 무시) |
| `providers_dir` / `memory_budget_gb` | `[server]` | 경로(목록), 실수 (GiB) | 경로 B SPI v2 프로바이더 루트 및 총 UMA 상한 (기본값 RAM의 `81%`) |
| `max_concurrency` | `[engine]` | `1..8` (템플릿 `4`) | 다중 사용자 동시 배치 슬롯 수 (`B`/`C`) |
| `max_context` | `[engine]` | `1024..1048576` (템플릿 `262144`) | 컨텍스트 윈도우 길이 (`L`, `256K+` 지원) |
| `kv_dtype` | `[engine]` | `"bf16"` \| `"affine4_g128"` | KV 캐시 저장 형식 (`affine4_g128` = `0.5625 B/val`, `0-ULP` 검증 완료) |
| `prefill_linear_mode` | `[engine]` | `"auto"` \| `"bf16"` \| `"w4a8"` | 프리필 선형 경로 (`auto`는 `mivfp4`/`mivfp4e`에서 `W4A8`, `oQ`/`MXFP4`에서 `BF16` 활성화; 디코딩은 항상 정확한 `W4A16` 유지) |
| `prefill_attention_mode` | `[engine]` | `"exact_nax"` \| `"sage2"` | 프리필 어텐션 (`sage2` = `INT8` QK + `FP16` PV) |
| `prefill_sparse_minference` | `[engine]` | `true` \| `false` | `sage2` 위에서 동작하는 동적 수직-슬래시 블록 희소성 |
| `prefill_cache_blend` | `[engine]` | `true` \| `false` | 비프리픽스 RAG KV 선택적 재계산 (`CacheBlend`) |
| `prefill_ane_mode` | `[engine]` | `"off"` \| `"auto"` \| `"compact_int8"` \| `"ultra_fp16_swiglu"` | Dual-ANE 2.0 공동 실행 (`auto`는 Dense에서 80코어 웨이브 트리밍 + 비동기 `gdn_z`, MoE에서 `shared_expert` 오프로드 활성화, 카나리 우회 가드 포함) |
| `rolling_prefix_cache` / `prefix_cache_gb` | `[engine]` | `bool`, `0..128` | 멀티턴 롤링 UMA 프리픽스 재사용 및 `<think>` 앵커 복구 |
| `lora_adapter` / `lora_mode` | `[engine]` | 경로, `"merge"` \| `"bypass"` | 네이티브 PEFT / `mlx-lm` LoRA (`merge` = 로드 시 UMA 융합, `bypass` = 런타임 `BF16` 핫스왑) |
| `backend` / `draft_tokens` | `[speculative]` | `"auto"` \| `"none"` \| `"mtp"` \| `"dflash2"`, `0..7` | 투기적 디코딩 백엔드 (`auto`는 `dflash2` → `mtp` → `none` 순으로 선택) |
| `sampling_contract` | `[engine]` | `"position_coupled_v1"` \| `"legacy_rejection_v1"` | GPU 제로 리드백 검증 (`position_coupled_v1` 기본값) |

전체 주석 레퍼런스: [`serve/config/ninfer-metal.toml.example`](../../../serve/config/ninfer-metal.toml.example).

---

## 8. 저수준 CLI, 데몬 및 C++ 라이브러리 (`miv/`)

1. **`m5rt_runner`** — 직접 토큰 ID CLI 러너 (단일 스트림, `B=1..8` 배치, `DFlash2`/`MTP`, NDJSON 출력):
   ```bash
   ./build/release/miv/m5rt_runner \
     --artifact /path/to/model.miv \
     --config /path/to/config.json \
     --prompt 151644,8948,198,2610,525,264 \
     --max-context 8192 --max-new-tokens 128
   ```
2. **`mseries_backendd`** — AF_UNIX NDJSON RPC v2 사이드카 데몬 (`--describe`, `hello`, `load`, `submit`, `cancel`, `reload_lora`, `trim_cache`, `set_scheduler_hint`, `shutdown`):
   ```bash
   ./build/release/miv/mseries_backendd --socket /tmp/ninfer-metal.sock --exit-on-disconnect
   ```
3. **`libomlx_m5_core_runtime.a`** — [`miv/include/omlx_m5/engine.h`](../../../miv/include/omlx_m5/engine.h)를 통해 `omlx::m5::Engine`을 직접 임베딩.
4. **`omlx_m5_native`** — 선택 사항인 Nanobind Python 모듈 (`-DOMLX_M5_BUILD_PYTHON=ON`).
