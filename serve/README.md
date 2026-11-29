# `serve/` — Standalone Native C++20 OpenAI Server (`ninfer-metal-serve`)

`serve/` contains the standalone zero-Python, zero-MLX OpenAI-compatible HTTP/SSE server, embedded offline web console (`/`), shared default config (`config/ninfer-metal.toml`), and 1-click launcher (`scripts/start_ninfer_serve.sh`).

## Layout

- `apps/ninfer_metal_serve.cpp` — Standalone CLI & HTTP/SSE entrypoint.
- `src/serve/` — HTTP/SSE server (`cpp-httplib`), C++ BPE tokenizer (`utf8proc`), Jinja chat templates (`llama-jinja`), `<think>` + Qwen `<tool_call>` streaming parser, `MultiModelHost`, `ProviderRegistry`, and `UdsSidecarBackend` (for parallel Path B SPI v2 microkernels).
- `src/serve/web/` — Embedded web dashboard compiled into `ninfer-metal-serve`.
- `config/ninfer-metal.toml` & `config/ninfer-metal.toml.example` — Shared M5+ default configuration (symlinked by `omlx-extend/config/` for zero-duplication reuse).
- `scripts/start_ninfer_serve.sh` — 1-click launcher (symlinked by `omlx-extend/scripts/start_ninfer_serve.sh`).
- `tests/` — `omlx_m5_serve_e2e` and `omlx_m5_mock_spi_provider`.

## Quick Launch

```bash
./serve/scripts/start_ninfer_serve.sh /path/to/model-dir
```
