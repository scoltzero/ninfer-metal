# `serve/` — Standalone Native C++20 OpenAI Server (`ninfer-metal-serve`)

`serve/` contains the standalone zero-Python, zero-MLX OpenAI-compatible HTTP/SSE server, embedded offline web console (`/`), default config (`config/ninfer-metal.toml`), and 1-click launcher (`scripts/start_ninfer_serve.sh`).

## Layout

- `apps/ninfer_metal_serve.cpp` — Standalone CLI & HTTP/SSE entrypoint.
- `src/serve/` — HTTP/SSE server (`cpp-httplib`), C++ BPE tokenizer (`utf8proc`), Jinja chat templates (`llama-jinja`), `<think>` + Qwen `<tool_call>` streaming parser, `MultiModelHost`, `ProviderRegistry`, and `UdsSidecarBackend` (for parallel Path B SPI v2 microkernels).
- `src/serve/web/` — Embedded web dashboard compiled into `ninfer-metal-serve`.
- `config/ninfer-metal.toml` & `config/ninfer-metal.toml.example` — Default M5+ configuration and full commented reference (incl. `[engine]`, per-model `[models."<id>"]`, and `[[models]]` KV acceleration & Dynamic YaRN settings).
- `scripts/start_ninfer_serve.sh` — 1-click launcher.
- `tests/` — `omlx_m5_serve_e2e` (covers TOML/env/CLI/per-model override precedence, UDS SPI passthrough, `/v1/models`, `/health`, `/metrics`) and `omlx_m5_mock_spi_provider`.

## Quick Launch

```bash
# Default native 256K lossless launch
./serve/scripts/start_ninfer_serve.sh /path/to/model-dir

# 1M Ultra-Long Context with Dynamic YaRN + ActKV-Lite + KVMem NVMe 2-tier recall
./serve/scripts/start_ninfer_serve.sh /path/to/Qwen3.8-27B-MIVFP4e \
  --max-context 1048576 \
  --kv-dtype affine4_g128 \
  --kv-accel-mode kvmem_actkv \
  --actkv-budget-tokens 16384 \
  --actkv-reserve-tokens 2048 \
  --kvmem-disk-gb 32 \
  --kvmem-recall-top-pages 16 \
  --rope-scaling-mode dynamic_yarn
```

## KV Acceleration & 512K / 1M Dynamic YaRN Configuration

Supported in `[engine]`, `[models."<id>"]` / `[[models]]`, CLI flags, and environment variables (precedence: CLI > per-model TOML > env > `[engine]` > defaults):

| TOML Key | CLI Flag | Environment Variable | Default |
|---|---|---|---|
| `kv_accel_mode` | `--kv-accel-mode` | `NINFER_KV_ACCEL_MODE` | `"off"` (`off` \| `actkv_lite` \| `kvmem` \| `kvmem_actkv`) |
| `actkv_budget_tokens` | `--actkv-budget-tokens` | `NINFER_ACTKV_BUDGET_TOKENS` | `0` (`0` = auto) |
| `actkv_reserve_tokens` | `--actkv-reserve-tokens` | `NINFER_ACTKV_RESERVE_TOKENS` | `2048` (`< budget` when `budget > 0`) |
| `actkv_sink_pages` | `--actkv-sink-pages` | `NINFER_ACTKV_SINK_PAGES` | `2` (`128` tokens) |
| `actkv_adaptive_budget` | `--[no-]actkv-adaptive-budget` | `NINFER_ACTKV_ADAPTIVE_BUDGET` | `true` |
| `actkv_lrfu_decay` | `--actkv-lrfu-decay` | `NINFER_ACTKV_LRFU_DECAY` | `0.95` (in `(0, 1]`) |
| `kvmem_disk_path` | `--kvmem-disk-path` | `NINFER_KVMEM_DISK_PATH` | `""` (default cache dir) |
| `kvmem_disk_gb` | `--kvmem-disk-gb` | `NINFER_KVMEM_DISK_GB` | `32.0` (`>= 0` GiB) |
| `kvmem_recall_top_pages` | `--kvmem-recall-top-pages` | `NINFER_KVMEM_RECALL_TOP_PAGES` | `16` |
| `rope_scaling_mode` | `--rope-scaling-mode` | `NINFER_ROPE_SCALING_MODE` | `"off"` (`off` \| `dynamic_yarn` \| `static_yarn`) |
| `rope_yarn_factor` | `--rope-yarn-factor` | `NINFER_ROPE_YARN_FACTOR` | `0.0` (`0` = auto; `static_yarn` > `1.0`) |
| `rope_yarn_original_max_position_embeddings` | `--rope-yarn-original-max-position-embeddings` | `NINFER_ROPE_YARN_ORIGINAL_MAX_POSITION_EMBEDDINGS` | `0` (`0` = model `config.json`) |
| `rope_yarn_beta_fast` | `--rope-yarn-beta-fast` | `NINFER_ROPE_YARN_BETA_FAST` | `32.0` (`> beta_slow`) |
| `rope_yarn_beta_slow` | `--rope-yarn-beta-slow` | `NINFER_ROPE_YARN_BETA_SLOW` | `1.0` (`> 0`) |
| `rope_yarn_mscale` | `--rope-yarn-mscale` | `NINFER_ROPE_YARN_MSCALE` | `0.0` (`0` = auto `0.1*ln(f)+1`) |

## Runtime Telemetry (`/v1/models`, `/health`, `/metrics`)

- **`GET /v1/models`, `GET /v1/models/:id`, `GET /health`**: Report `kv_arch_adapter`, `kv_accel_mode`, `kv_accel_mode_effective`, `kv_accel_active`, `kv_accel_inactive_reason`, `kv_active_pages`, `kv_evicted_pages_total`, `kvmem_offloaded_bytes`, `kvmem_recalled_pages_total`, `kvmem_session_restores_total`, `rope_scaling_mode`, `rope_yarn_factor_effective`, `rope_yarn_active`, `kv_physical_pool_pages`, and `kv_logical_max_pages`.
- **`GET /metrics` (Prometheus)**: Exports both server-aggregate metrics (`ninfer_metal_kv_active_pages`, `ninfer_metal_kv_evicted_pages_total`, `ninfer_metal_kvmem_offloaded_bytes`, `ninfer_metal_kvmem_recalled_pages_total`, `ninfer_metal_kvmem_session_restores_total`, `ninfer_metal_kv_physical_pool_pages`, `ninfer_metal_kv_logical_max_pages`) and per-model labeled metrics (`ninfer_metal_model_kv_accel_active`, `ninfer_metal_model_kv_active_pages`, `ninfer_metal_model_kv_evicted_pages_total`, `ninfer_metal_model_kvmem_offloaded_bytes`, `ninfer_metal_model_kvmem_recalled_pages_total`, `ninfer_metal_model_kvmem_session_restores_total`, `ninfer_metal_model_rope_yarn_active`, `ninfer_metal_model_rope_yarn_factor_effective`, `ninfer_metal_model_kv_physical_pool_pages`, `ninfer_metal_model_kv_logical_max_pages`).

Full configuration & benchmark reference: [`../docs/getting-started.md`](../docs/getting-started.md) · [`../docs/benchmarks/kv_accel_512k_1m_benchmarks.md`](../docs/benchmarks/kv_accel_512k_1m_benchmarks.md).
