# MIV Gateway 全客户端（9 大 Harness）兼容层与修饰器架构方案

> [!IMPORTANT]
> **核心设计原则：外宽内精，装饰器隔离，一次到位。**
> 对标本机 **oMLX v0.8.4**（`/Applications/oMLX.app/Contents/Resources/omlx`）全部 9 大集成应用与协议源码，将兼容性从“出问题打补丁”升级为 **4 大横切契约层（发现与路由层、长 Prefill 保活层、双阶段入站请求修饰器、三阶段出站流式/工具修饰器）**，同时保持对 `third_party/sgl-model-gateway` 核心路由最小侵入。

---

## 1. 全景画像：oMLX 9 大本地 Harness 协议矩阵与 MIV 现状差距

通过对 `/Applications/oMLX.app/Contents/Resources/omlx/integrations/*`、`api/*`、`adapter/*` 与 `server.py` 的逐文件拆解，9 个本地应用在底层的真实协议分布与核心卡点如下：

| Harness 应用 | 底层 SDK / 线协议 | 核心调用端点 | oMLX 源码中的专属适配特征 | 当前 `feat/sgl-model-gateway` 核心缺口 |
| :--- | :--- | :--- | :--- | :--- |
| **1. Claude Code & Claude Desktop** | Anthropic TS SDK / Desktop 3p Gateway | `GET /v1/models`<br>`POST /v1/messages`<br>`POST /v1/messages/count_tokens` | • Desktop 强校验 `claude-opus`/`sonnet`/`haiku` 3 档 ID 及 5 个网关字段<br>• 2.1.154+ `messages[]` 内嵌 `role:"system"`<br>• 剥离计费头与 `<total_tokens>` 保 KV 缓存<br>• 拦截嵌套 `WebSearch` 请求调本地搜索<br>• 自动安全分类器限制思考预算 `256`<br>• 非空 `thinking.signature` + `cache_read_input_tokens` 互斥计量<br>• 10s `event: ping` SSE 保活 | • **P0**：缺 SSE `ping` 保活；`thinking.signature` 为空串 `""`（破坏 SDK）；缺默认思考模型隐式 `adaptive` 导致裸吐 `<think>`<br>• **P0**：Desktop 3p 缺 3 档模型条目与网关字段，`HarnessConfigGenerator.swift` 写错路径<br>• **P1**：`WebSearch` 拦截漏接；无 `input_schema` 服务端工具被转成假 `{}` 工具；`cache_read_input_tokens` 恒为 0 |
| **2. Codex CLI & Codex App** | OpenAI Codex Rust (`>=0.148`) | `POST /v1/responses`<br>`POST /v1/responses/input_tokens`<br>`POST /v1/responses/{id}/cancel` | • 探测二进制内置 `base_instructions` 写入 `model_catalog_json`<br>• `previous_response_id` 继承首轮 `instructions` 与 `tools`<br>• 兼容 `compaction`、`shell_call`、`apply_patch_call`、多模态工具输出、`ns__fn` 命名空间<br>• `reasoning.summary` / `encrypted_content` 跨轮回放<br>• 10s `response.in_progress` 保活 | • **P0**：`previous_response_id` 续写丢失首轮 `instructions` 和 `tools`；缺 `response.in_progress` 保活<br>• **P1**：`HarnessConfigGenerator.swift` 用 6 行短文本覆盖了 Codex 原生 `apply_patch` 系统指令；`extract_reasoning_item_text` 漏读 `summary[]`；`function_call_output` 为 dict 时报 400 |
| **3. DeepSeek Harness (DSH)** | `@deepseek-ai/dsh-llm-pi-ai` (`@mariozechner/pi-ai`) | 默认 `POST /v1/responses`<br>可选 `/v1/chat/completions` 或 `/v1/messages` | • 行级无损拼接 `profiles/{desktop,web}/cordis.patch.yml`（保留用户插件与 `!!js` 标签）<br>• `.credentials.yaml` 强制 `0600` 权限与合法空结构<br>• 清理嵌套 `DSH_*` 环境变量 | • **P0**：缺 SSE 保活；`HarnessConfigGenerator.swift` 全量覆写毁坏用户 `cordis.patch.yml` 且空密钥 YAML 非法<br>• **P1**：`miv/<model>` 前缀未剥离；`previous_response_id` 丢 `instructions` |
| **4. OpenCode** | Vercel AI SDK (`@ai-sdk/openai-compatible`) | `POST /v1/chat/completions` (`include_usage: true`) | • 配置模型为 `omlx/<id>`，声明 `modalities` 与 `attachment: true`<br>• 内联 `type:"file"` 附件经 MarkItDown 转 `<attached_file>` 文本 | • **P0**：缺 `/v1/chat/completions` JSON chunk 保活<br>• **P1**：未剥离 `<provider>/<model>` 前缀；`miv-gateway` 漏接 `/internal/markitdown/preprocess`，且 `strip_media_for_smg` 漏掉 `"file"` |
| **5. OpenClaw** | `@mariozechner/pi-ai` (`openai-completions`) | `POST /v1/chat/completions` (本地 `:18789` 网关) | • **严苛超时（~15s）且无法解析 `: keep-alive` 注释**！必须连接建立即刻发首帧 `chat.completion.chunk`（同 `id`、带 `role:"assistant"`）并每 10s 续发 | • **P0（必断连）**：当前 Prefill 期间 0 字节输出，任何超过 15 秒的上下文 Prefill 100% 触发 OpenClaw 超时断连！ |
| **6. Hermes Agent** | NousResearch Python (`openai` SDK) | `POST /v1/chat/completions` (流式 & 非流式) | • 强制校验 `>=64K` 上下文窗口<br>• 兼容 Hermes 专属工具格式 `<\|tool_call_start\|>[fn(k=v)]<\|tool_call_end\|>`<br>• `reasoning_effort: "xhigh"` 映射<br>• 非流式 2s 后发送 `" "` 空白符保活 | • **P0**：缺 SSE chunk 保活与非流式 JSON `" "` 保活<br>• **P1**：C++ 硬编码所有模型走 `qwen` 工具解析器，缺 Hermes 方言兜底 |
| **7. Pi** | `@earendil-works/pi-coding-agent` (`pi-ai`) | `POST /v1/chat/completions` | • 启动参数 `--model omlx/<id>`<br>• 依赖 `pi-ai` 标准 `chat.completion.chunk` 保活与 `reasoning_content` 流 | • **P0**：缺 `chat.completion.chunk` 保活<br>• **P1**：缺 `<provider>/<model>` 前缀剥离与非 Qwen 模型解析路由 |
| **8. Mistral Vibe** | `mistral-vibe` (`httpx` OpenAI generic) | `POST /v1/chat/completions` | • 进程级注入 `VIBE_PROVIDERS` / `VIBE_MODELS` (`thinking:"off"`)<br>• 若加载 Mistral/Devstral 权重，解析 `[TOOL_CALLS]name[ARGS]{...}` 与无空格 `[TOOL_CALLS][...]` | • **P0**：缺 SSE 保活<br>• **P1**：`c_bridge.cpp` 硬编码 `qwen25` 工具解析器，且 SMG 的 `MistralParser` 不兼容无空格 `[TOOL_CALLS][` 与 Devstral `[ARGS]` |
| **9. Copilot CLI** | `@github/copilot` BYOK (`wireApi: "responses"`) | `GET /v1/models`<br>`POST /v1/responses` | • **直接拉取公开 `GET /v1/models`**，按 `model_type in ("llm","vlm")` 过滤聊天模型，读取 `reasoning_levels` 与 `enable_thinking` | • **P1（实锤污染）**：虚拟模型 `markitdown` 缺少 `"model_type": "markitdown"`，被误判为聊天 LLM 写进 `~/.copilot/providers.json`！且 `/v1/models` 缺 `model_type`/`modalities`/`reasoning_levels` |

---

## 2. 总体目标架构：四层横切契约与双端修饰器流水线

不再散点修改 SMG 内部逻辑，而是在 `serve/rust/miv-gateway` 与 `serve/src/serve/` 建立清晰的四层流水线：

```mermaid
flowchart TD
    Client["9 大本地 Harness / CC Switch 代理"] --> Edge["Layer 1: 路径重写、模型发现与别名路由<br/>(middleware.rs / miv_control_plane.cpp)"]
    Edge --> AuxHooks["Layer 2A: 辅助服务前置拦截<br/>Claude WebSearch & MarkItDown 附件转换"]
    AuxHooks --> Compat["Layer 2B: compat::normalize (语义归一修饰器)<br/>产出标准 miv_body (C++ Prompt & count_tokens 共用)"]
    Compat --> SmgShim["Layer 2C: smg_shim::pacify (SMG 门禁安抚垫片)<br/>克隆产出 smg_body 喂给 SMG ValidatedJson"]
    Compat --> CppPrep["Layer 2D: C++ 模板前消息修复与引擎提交<br/>(c_bridge.cpp / chat_template.cpp / L3 Turn-Splice)"]
    SmgShim --> SmgRouter["SMG In-Process gRPC Router"]
    CppPrep --> Scheduler["MivScheduler 非阻塞流 + UTF-8 拼包 + 协议归一"]
    Scheduler --> OutDec["Layer 3: MivReasoningDecorator + MivToolDecorator<br/>深度感知边界扫描 / 缩进保留 / 多方言兜底"]
    OutDec --> SmgRouter
    SmgRouter --> Keepalive["Layer 4: 协议感知 SSE 首帧+10s 保活 / 非流式空白保活<br/>模型名回显还原 & Anthropic 错误/签名/缓存统计修正"]
    Keepalive --> Client
```

---

## 3. 分模块详细实施清单

### 模块一：模型发现、别名路由与生命周期修复（Layer 1 & Layer 4）

1. **协议感知保活器（`serve/rust/miv-gateway/src/keepalive.rs` + `scheduler.rs` + `inference.rs`）—— 最高优先级 P0**
   - **非阻塞流建立**：重构 `MivScheduler::generate`（[scheduler.rs](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/serve/rust/miv-gateway/src/scheduler.rs)），立即返回 gRPC `ResponseStream` 并在后台任务中执行 `submit_chat`，确保长上下文 Prefill 开始前 HTTP 200 SSE 响应头就能发出。
   - **SSE `chunk` 模式（默认，兼容 OpenClaw ~15s 超时）与 `comment` 模式**：读取 C++ `ServerConfigView.sse_keepalive_mode`：
     - `/v1/chat/completions` & `/v1/completions`：流打开即刻及每 10s 发送合法 `chat.completion.chunk`（复用真实流 `id`、`created`、`request.model`，首帧含 `delta: {"role": "assistant", "content": ""}`，后续帧 `delta: {"content": ""}`，收到引擎首个真实 chunk 后停止并对齐 `id`）。
     - `/v1/messages`：每 10s 发送 `event: ping\ndata: {"type": "ping"}\n\n`。
     - `/v1/responses`：在 `response.created` 之后、首个输出事件之前，每 10s 发送 `event: response.in_progress`（维护递增 `sequence_number`）。
   - **非流式 JSON 空白保活（`stream: false`）**：超过 `2.0s` 宽限期仍未完成时（快速 4xx 校验错误仍在 2s 内原样返回状态码），切换为流式 `application/json`，每 `10s` 写入单个合法前导空白 `" "`，直至最终 JSON 载荷写出。
2. **模型解析、回显与 `/v1/models*` 元数据补完（[miv_control_plane.cpp](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/serve/src/serve/miv_control_plane.cpp) + [server.rs](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/serve/rust/miv-gateway/src/server.rs)）**
   - **路由顺序修复**：在 `/v1/models/{*id}` 之前显式注册 `GET /v1/models/status`，返回完整模型运行态与能力字典；在 [middleware.rs](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/serve/rust/miv-gateway/src/middleware.rs) 补齐精确 `/v1/v1`、裸 `/tokenize` → `/v1/tokenize`、裸 `/detokenize` → `/v1/detokenize`，并将 `/v1/rerank`、`/rerank` 转发至 `proxy_aux`。
   - **模型 ID 解析链对齐 oMLX**：支持 ` exact` → `大小写不敏感匹配` → `api_alias` → `Claude 3 档独立槽位（claude-opus* / claude-sonnet* / claude-haiku*，全端点生效）` → **剥离 `<provider>/` 前缀（如 `miv/<id>`、`omlx/<id>`）后重走上述匹配**；修复 `"inference"` 鉴权模式下 `GET /v1/models/{id}` 和 `GET /v1/responses/{id}` 误返 401 的问题。
   - **保留客户端请求的 `model` 名称回显**：在 `ReqCtx` 记录原始 `requested_model`，响应体与 SSE chunk 回显客户端请求名（如 `claude-sonnet-4-6`），仅内部路由使用物理 `resolved_id`。
   - **`/v1/models` 字段补齐**：
     - 为虚拟模型 `markitdown` 补上 `"model_type": "markitdown"`（彻底修复污染 Copilot CLI 模型列表的 Bug）；
     - 为常规模型补齐 `"model_type"`（`"llm"` / `"vlm"`）、`"modalities"`、`"reasoning_levels"`（与 `reasoning_efforts` 并存）、`"enable_thinking"`；
     - 当启用 Claude Desktop 网关兼容时，在 `GET /v1/models` 追加 `claude-opus`、`claude-sonnet`、`claude-haiku` 条目及 5 个必填字段（`display_name`, `created_at`, `anthropic_family_tier`, `is_family_default`, `max_tokens`）。
3. **接回迁移遗漏的 C++ 生命周期回调（[ffi.rs](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/serve/rust/miv-gateway/src/ffi.rs) + [scheduler.rs](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/serve/rust/miv-gateway/src/scheduler.rs)）**
   - 在流正常结束时调用 `miv_bridge_record_assistant_turn`（**恢复 `PromptPreparationCache` L3 Turn-Splice 增量拼接命中**，避免多轮 Agent 每次重渲染 100K 历史）；
   - 在客户端断连取消时调用 `miv_bridge_record_client_disconnect`；在 Responses 存储变更时同步 `miv_bridge_set_responses_store_count`。

---

### 模块二：双阶段入站请求修饰器 + 辅助服务拦截（Layer 2）

1. **接回已有的 Aux 前置拦截（[inference.rs](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/serve/rust/miv-gateway/src/inference.rs)）**
   - **Claude Code 嵌套 `WebSearch`**：在 `POST /v1/messages` 入口调用 `miv_bridge_is_anthropic_web_search_request`，命中时直接转发至 Aux `POST /internal/anthropic/web_search`（支持 JSON 与 Anthropic SSE 双格式返回）。
   - **MarkItDown 内联文件预处理**：检测请求消息中包含 `type: "file"` / `input_file` 时，先调用 Aux `POST /internal/markitdown/preprocess` 转为 `<attached_file>` 文本块（容忍历史轮次缺失 `file_data`），并在 `strip_media_for_smg` 中补上 `"file"` 兜底清理。
2. **第 1 层 `compat::normalize` 语义归一修饰器（[compat.rs](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/serve/rust/miv-gateway/src/compat.rs)）**
   - **`normalize_chat` (`/v1/chat/completions`)**：
     - `messages[].tool_calls[].function.arguments`：JSON 对象（dict）自动序列化为字符串，空串/纯空白 `""` 归一为 `"{}"`；
     - `messages[].content`：`user`/`system`/`developer`/`tool` 上的 `null` 归一为 `""`；数组内的 `input_text` / `output_text` 归一为 `text`；
     - `tools` 与 `tool_choice`：支持平铺 Responses 风格与 Anthropic `input_schema` 风格工具自动转 OpenAI `function` 结构；支持 OpenAI `namespace` 对象展平；
     - `stop`：过滤数组中的空字符串 `""`，全空时移除 `stop`；
     - 顶层 `enable_thinking` 同步写入 `chat_template_kwargs.enable_thinking`；vLLM `structured_outputs` / `guided_json` / `guided_regex` / `guided_choice` / `guided_grammar` 归一为 `response_format` / `regex` / `ebnf`。
   - **`normalize_messages` (`/v1/messages`)**：
     - 剥离非拦截轮次中无 `input_schema` 的服务端工具（`web_search_*`, `computer_*`, `code_execution_*`, `bash_*`, `text_editor_*`，同步修复 `c_bridge.cpp:convert_anthropic_tools_to_openai` 不再生成空 `{}` 假函数）；
     - 无 `mcp_servers` 时自动剥离孤立 `mcp_toolset`；
     - 将纯文本 `document`（`source.type == "text"` 或 `text/plain` base64）解码为 `[title]\n...` `text` 块，并将历史 `web_search_tool_result` / `search_result` 降级为可读文本块，避免被 `strip_media_for_smg` 清空。
   - **`normalize_responses` & `resolve_responses_history` (`/v1/responses`)**：
     - **`previous_response_id` 完整继承**：当续写轮次省略 `instructions` 或 `tools` 时，从 `chain.responses` 最近存储记录自动继承 `instructions` 与 `tools`；移除 `strip_media_for_smg` 上的 `!previous_response_id` 跳过条件；
     - `function_call_output` / `custom_tool_call_output`：`output` 为 JSON 对象时自动序列化为字符串；含 `input_image` 时保留 `[image attachment]` 占位而非变空串；
     - `extract_reasoning_item_text`：增加 `summary[].text` 兜底提取，`text_of_parts` 改用 `"\n"` 拼接；
     - 当非 Harmony 模型收到内置 `{"type": "shell" | "local_shell" | "apply_patch"}` 工具声明时，自动合成对应的可调用 `function` 工具定义，并在出站时还原或兼容客户端调用。
3. **第 2 层 `smg_shim::pacify` SMG 门禁安抚垫片（只改 `smg_json`，不污染 `miv_body`）**
   - `/v1/messages`：`max_tokens` 缺失或为 `null` 时填 `32768`；`thinking: {"type": "enabled"}` 缺省或 `null` `budget_tokens` 时填 `1024`，若 `max_tokens <= budget_tokens` 则在 `smg_json` 扩充 `max_tokens = budget_tokens + 1024`；当目标模型为默认思考模型（`think_in_prefill == true`）且请求未传 `thinking` 时，在 `smg_json` 注入 `"thinking": {"type": "adaptive"}` 以激活 SMG 的 `separate_reasoning`（避免裸 `<think>` 漏进正文块）；`/v1/messages*` 上任何 >=400 错误响应统一包装为 Anthropic `{"type": "error", "error": {...}}`。
   - 采样与协议锁死旁路：在 `smg_json` 上将越界 `temperature`、`top_p`（如 `0.0`）、penalties 及超 4 个的 `stop` 垫片至 SMG 合法区间（真实采样仍由 C++ `miv_body` 按 `clamp_sampling_params` 处理并返回 `X-MIV-Clamped-*` 头）；在 [chat.rs](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/third_party/sgl-model-gateway/crates/protocols/src/chat.rs#L662) 旁路云端专属的 `ProviderProfile::validate_chat`。
   - 结构化输出补齐：在 `scheduler.rs` 提取 Anthropic `output_config.format` 编译 `llguidance`；在 `request_intent.cpp` 中，只要启用了结构化语法约束且未显式传 `thinking_budget`，统一钳制 `effective_thinking_budget = min(max_tokens / 2, 4096)` 防止思考耗尽 `max_tokens` 死锁；`best_effort_json` 模式下自动剥离输出外层 ```` ```json ```` 围栏。
4. **C++ 模板前统一消息修复与引擎停止词补齐（[c_bridge.cpp](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/serve/src/serve/c_bridge.cpp) + [chat_template.cpp](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/serve/src/serve/chat_template.cpp)）**
   - 抽取共享 `repair_messages_for_template`（同时供 `prepare_chat_internal` 和 `miv_bridge_render_chat_template` 调用）：合并连续同角色消息（修复中段 `<system-reminder>` 转 `user` 后产生连续 `user`+`user` 炸严格模板的问题）、保护 `assistant(tool_calls)` → `tool` 紧邻关系不被插入打断、剔除空洞 `assistant` 消息、按 `tool_calls` 顺序重排乱序 `tool` 结果、为无原生 `tool` 角色的模板提供文本降级、去重同时出现在 `content` 与 `reasoning_content` 的相同 `<think>`；
   - 支持 `continue_final_message: true`、`partial: true` 及 `/v1/messages` 末尾 `assistant` 预填续写（`add_generation_prompt = false`）；
   - 在 `miv_bridge_submit_chat` 中补齐 `submit_req.stop_token_seqs`，并支持思考区间内跳过普通停止词（`stop_skips_reasoning`）。

---

### 模块三：三阶段出站流式、推理与工具解析修饰器（Layer 3）

1. **阶段 1：模型协议规格表 `ModelProtocolSpec` 与有状态 UTF-8 拼包（`protocol.rs` + `tokenizer.rs` + `scheduler.rs`）**
   - C++ `LoadedModelMetadata` 导出真实 `model_type` 与模板特征，废除 `c_bridge.cpp:2438` 将所有模型硬编码为 `qwen3` / `qwen3_coder` 的临时写法，自动映射 Qwen、DeepSeek V3/V4、GLM-4.5/4.7/5、Mistral/Devstral、Gemma 4、Harmony (`gpt-oss`)、Hermes、MiniMax M2/M3、Llama/Pythonic、Kimi。
   - `BridgeTokenizer` 按 `ModelProtocolSpec` 动态保留对应协议控制词元（不再局限于 4 个硬编码标签），防止 `<｜DSML｜`、`[TOOL_CALLS]`、`<|tool_call_start|>`、`<|channel>`、`<mm:think>` 被 `skip_special_tokens` 误删。
   - **跨 Token UTF-8 完整性缓冲**：在 `MivScheduler::response_stream` 中缓存 1–3 个未闭合 UTF-8 字节 token 直至码点完整再下发 chunk，彻底消灭字节级 BPE 模型中文/Emoji 偶发 `U+FFFD`（）乱码。
   - 支持解析器驱动的提前停机（如 DeepSeek V4 闭合 `</｜DSML｜tool_calls>` 后立即终止流）及 `<mm:think>` / `<|channel>thought...<channel|>` 到 `<think>...</think>` 的流式归一。
2. **阶段 2：`MivReasoningDecorator`（`reasoning_decorator.rs`）**
   - 修复非流式 `detect_and_parse_reasoning` 吞掉 `<think>` 前置正文的 Bug；
   - **首段限定（Leading-Only）守卫**：一旦在思考块外输出了非空白正文，后续代码块/讲解中的字面量 `<think>...</think>` 原样保留为正文；思考关闭状态下模型偶发吐出的孤立前导 `</think>` 静默吸收；
   - **思考内工具调用自动闭合提取（Tool-in-Thinking）**：当模型在 `<think>` 内漏写 `</think>` 直接输出 `<tool_call>` / `<function=` / `<｜DSML｜` / `[TOOL_CALLS]` / `<|tool_call_start|>` 时，立即闭合推理流并将工具载荷转交工具解析器，杜绝 Agent 卡死；
   - **未闭合 `<think>` 正常结束恢复**：当 `finish_reason == "stop"` 且无正文、无工具调用时，将未闭合思考缓冲提升为正文返回，避免客户端拿到空消息。
3. **阶段 3：`MivToolDecorator` 与深度感知结构扫描器（`tool_decorator.rs` + `qwen_xml.rs` / `helpers.rs`）**
   - **$O(n)$ 嵌套边界扫描器（对齐 oMLX `_XmlFunctionBoundary` 与 `legacy/output_parser.cpp`）**：追踪 `<parameter=...>` 嵌套深度、`<![CDATA[...]]>` 与 JSON 字符串转义状态，确保 `write_file` / `edit_file` / `apply_patch` 写入含字面量 `</parameter>`、`</function>`、`</tool_call>` 的源码时**绝不截断**；
   - **保留代码首尾水平缩进**：将 `qwen_xml.rs` 参数提取的 `.trim()` 改为 `strip_single_edge_newlines`（仅剥离紧贴标签的单个 `\r?\n`，完整保留空格与 Tab 缩进！）；
   - **全位置裸标签与合包拆分**：拆分单个 `<tool_call>` 内连续多个 `<function=...>`；在任意位置（含第 2+ 个调用）支持裸 `<function=NAME>`（收紧触发条件：要求 `>` 后紧跟换行/空白 + `<parameter=` 或 `</function>`，且支持无 `</tool_call>` 直达 EOS 闭合）；支持无换行的 `<tool_call>{"name":...}</tool_call>`；
   - **Schema 联合类型强转与参数修复**：展开 `anyOf` / `oneOf` / `type: ["string", "null"]` 联合类型（确保 `"007"`、`"true"` 保持字符串），解包双重序列化的 JSON 字符串 `arguments`；
   - **跨协议工具名解析与多方言兜底**：统一支持 `functions.fn`、`ns.fn` / `ns__fn`、`:fn`（MCP 冒号后缀）映射及未声明工具透传（不吞调用、不漏裸 XML）；内置 Mistral `[TOOL_CALLS]name[ARGS]{...}` / 无空格 `[TOOL_CALLS][...]` 与 Hermes `<|tool_call_start|>[fn(...)]<|tool_call_end|>` 兜底解析。
4. **SMG Anthropic 出站补丁与 `MIV.app` 配置生成器修正**
   - 在 SMG `processor.rs` / `streaming.rs` 为 Anthropic `thinking` 块输出非空 `signature: "miv-reasoning"` 及流式 `SignatureDelta`，并按 `cache_control` 正确回填互斥的 `cache_read_input_tokens` / `cache_creation_input_tokens` / `input_tokens`；
   - 修复 [HarnessConfigGenerator.swift](file:///Users/luochuhan/repo/omlx-backend-m5ultra-ninfer/miv-app/Sources/MIVApp/ModelTools/HarnessConfigGenerator.swift)：补全 Codex 完整内置指令（含 `apply_patch` 规范）、将 DSH `cordis.patch.yml` 改为无损局部拼接并修复空 `.credentials.yaml`（`0600`）、修正 Claude Desktop 3p 配置路径。

---

## 4. 验证与交付计划（遵循 `stop-that-shit` 精简高效原则）

1. **先把当前工作区 Gemini 未提交的高兼容改动纳入审计基线**，在此基础上分模块干净落地上述 4 层架构（优先使用多 Agent 并行推进互不重叠的模块：C++ 桥接与控制面、Rust 入站/保活层、Rust 出站解析修饰器与 SMG 微补丁、Swift 配置生成器）。
2. **集中执行一次离线 Rust 单测 + `omlx_m5_serve_e2e` 回归套件**（新增覆盖 9 大 Harness 关键载荷特征的端到端断言：SSE 首帧保活、`previous_response_id` 继承、缩进无损 XML 工具写入、含闭合标签源码写入、Claude `signature` + `WebSearch`、Copilot `/v1/models` 过滤等）。
3. **重新签名打包 `dist/MIV.app` 并覆盖部署至 `m5ultra` 供真机全客户端实测**。
