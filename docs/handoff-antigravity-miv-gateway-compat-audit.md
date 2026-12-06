# Handoff & Audit Record for Antigravity: `miv-gateway` 多客户端高兼容度改造

- **目标分支**：`feat/sgl-model-gateway`（基于 `HEAD b71b05e3` 及工作区既有未提交改动增量实施）
- **核心目标**：将 `feat/sgl-model-gateway` 分支的嵌入式 `sgl-model-gateway (SMG v1.12.0)` + `llama-jinja` + `c_bridge` HTTP 前端从“严格协议/Schema 门禁模式（Fail-Fast）”切换为对齐 `main` 分支（`serve/legacy/`）甚至更强的**宽进严出（Postel 原则）高兼容模式**。
- **覆盖链路**：`Codex App`（macOS & Windows） ⇄ `CC Switch`（本地跨协议转发代理） / `Claude Code CLI` / `DSH` 等多客户端混合调用链路，重点容忍非标扩展字段、跨协议残留参数、长上下文压缩（Compaction）空工具请求、复杂 JSON Schema 及 `Qwen3.8`（含 `heretic` 微调权重）的 XML 工具调用变体。

---

## 1. 改造背景与 5 大根因定位

对比 `main` 分支（`serve/legacy/{http_server.cpp, openai_responses.cpp, output_parser.cpp}`）与 `feat/sgl-model-gateway` 分支源码，此前在真实客户端链路上暴露的故障归结为以下 5 个根因：

1. **缺省 `max_output_tokens` / `max_tokens` 被硬编码截断为 `2048` / `4096`**
   - `main` 分支在调用方省略输出上限时按 `target->max_output_tokens > 0 ? min(target->max_output_tokens, max_context) : min(32768, max(1, max_context / 2))` 动态给足预算（最高 `32768`）。
   - `feat` 分支的 `serve/src/serve/c_bridge.cpp` 在 `prepare_chat_internal` 与 `miv_bridge_submit_tokens` 中硬编码回退到了 `2048`（`/v1/messages` 在 `ChatParams` 中硬编码为 `4096`），导致 Codex App 未传 `max_output_tokens` 时频繁在 2048 tokens 处触发 `finish_reason = "length"` -> `Incomplete response returned, reason: max_output_tokens`。
2. **`/v1/responses` 的 `instructions` 系统提示词漏注入 & 多轮 `reasoning` 历史被丢弃**
   - `c_bridge.cpp` 仅把 `params.extra_instructions` 传给了 `classify_request_intent_prerender`，**从未拼入传给 `llama-jinja` 的 `normalized_msgs`**，导致 Codex App 的整个系统提示词（含 Windows PowerShell 环境与工具约束）在模型侧完全缺失。
   - `serve/rust/miv-gateway/src/inference.rs` 的 `responses_input_to_messages` 对 `Some("reasoning") => {}` 直接丢弃，且未将同轮连续的 `[reasoning, message(assistant), function_call]` 合并为单条 `assistant` 消息，破坏了 Qwen3.8 Jinja 模板的多轮思考链与工具配对结构。
3. **`QwenXmlParser` 流式严格函数名白名单导致裸 XML 泄漏（开头缺失 `<tool_call>`）**
   - `third_party/sgl-model-gateway/crates/tool_parser/src/parsers/qwen_xml.rs` 的 `parse_incremental` 在匹配到 `<tool_call>` 后立即将其从 `self.buffer` 中剥离，随后执行 `if tool_indices.contains_key(&function_name)` 门禁校验。
   - 当模型输出 `<function=read_file>` 而客户端（如 Windows Codex 仅声明 `exec_command`，或工具位于 `workspace.read_file` 命名空间）未在顶层精确声明同名工具时，解析器重置状态并将已剥去 `<tool_call>` 的剩余文本 `<function=read_file>...</function>\n</tool_call>` 直接拼入 `normal_text` 返回给用户，且 `finish_reason` 变为 `"stop"` 导致 Agent 循环中断。
   - 此外，`heretic` 等微调权重偶发在 `</think>` 后直接输出 `<function=NAME>...</function>\n</tool_call>`（省略开头的 `<tool_call>`）；部分自定义 `tokenizer.json` 将 `<think>`/`<tool_call>` 标为 `"special": true` 时也会被 `skip_special_tokens` 误删。
4. **多客户端 / CC Switch 转发下的严格协议门禁 400 拒绝**
   - Codex 触发上下文压缩（Compaction）或纯总结轮次时，`tools` 为 `[]` 或省略，但 CC Switch 或客户端配置模板仍附带 `tool_choice`（`"auto"`、`"required"`、`{"type": "auto"}` 或上一轮锁定的函数名），触发 SMG `HTTP 400: 'tool_choice' is only allowed when 'tools' are specified.`。
   - `responses.rs` 中请求侧工具结构体带 `#[serde(deny_unknown_fields)]`，客户端附加 `defer_loading`、`cache_control` 等扩展字段即报 400；`validate_conversation_id` 强制要求 `conv_` 前缀（拒绝代理生成的 UUID）；`validate_input_item` 拒绝空内容 `assistant` 消息与 0 字节输出的 `custom_tool_call_output`；`responses_to_chat` 遇到 Codex 原生 `compaction`、`shell_call`、`local_shell_call`、`apply_patch_call` 历史项直接报 400。
   - `/v1/chat/completions` 在 DSH / 通用 SDK 下常出现 `stream: false` 但模板残留 `stream_options`、传了 `top_logprobs` 未传 `logprobs: true`、`min_tokens > max_tokens` 等被 SMG 拒收的情况。
5. **严格 JSON Schema 门禁策略（`StrictJsonSchemaPolicy::Reject`）**
   - `serve/src/serve/config.h` 默认 `StrictJsonSchemaPolicy::Reject`，且 `scheduler.rs` 在 `LlgConstraint::compile` 遇到 `llguidance` 不支持的复杂 Schema 特性（如正则前瞻 `(?=...)`）时直接返回 HTTP 400 `invalid_response_format`，未降级至 `best_effort_unconstrained`。

---

## 2. 逐文件改动清单（供代码审计对照）

### 2.1 C++ 桥接与服务配置层

1. **`serve/src/serve/config.h`**
   - 将 `ServeConfig::strict_json_schema_policy` 默认值由 `StrictJsonSchemaPolicy::Reject` 改为 `StrictJsonSchemaPolicy::BestEffort`（保留 TOML `strict_json_schema_policy = "reject"` 与 CLI `--strict-json-schema-policy reject` 显式覆盖能力）。
2. **`serve/src/serve/c_bridge.cpp`**
   - 新增 `resolve_model_default_max_tokens(const ModelInstance &target)`：优先取 `min(target.max_output_tokens, target.max_context)`，未显式配置时取 `min(32768, max(1, target.max_context / 2))`。
   - 在 `prepare_chat_internal` 与 `miv_bridge_submit_tokens` 中，当 `default_max_tokens <= 0` 时统一回退到 `resolve_model_default_max_tokens(*target)`（`/v1/completions` 仍由 Rust 传入 `default_max_tokens = 256` 保持不变）。
   - 在 `prepare_chat_internal` 的显式 `messages_json` 分支（`/v1/responses` 与 `/v1/responses/input_tokens` 共用路径）中，若 `params.extra_instructions` 非空白，将其作为首条 `{"role": "system", "content": ...}` 注入 `normalized_msgs`（同步平移 `cache_indices`），再交由 `normalize_system_messages_for_template` 与前导 `developer`/`system` 消息合并及清理计费噪声；同时避免向 `classify_request_intent_prerender` 重复传入已合并的 `extra_instructions`。

### 2.2 Rust `miv-gateway` 适配层

3. **`serve/rust/miv-gateway/src/ffi.rs`**
   - 在 `ServerConfigView` 中新增 `#[serde(default)] pub strict_json_schema_policy: String`，供 Rust 调度层读取 C++ 侧实时配置。
4. **`serve/rust/miv-gateway/src/tokenizer.rs`**
   - 在 `BridgeTokenizer::new` 中，对字面量为 `"<think>"`、`"</think>"`、`"<tool_call>"`、`"</tool_call>"` 的词元强制置 `special[id] = false`，确保流式解码 `skip_special_tokens = true` 永不吞掉推理与工具边界标签，同时继续正常过滤 `<|im_end|>`、`<|im_start|>`、`<|endoftext|>`。
5. **`serve/rust/miv-gateway/src/compat.rs`**
   - 路由入口 `normalize(path, body)` 扩展覆盖 `RESPONSES_PATH`、`MESSAGES_PATH`、`CHAT_PATH` 三大端点：
     - **`/v1/responses` (`normalize_responses`)**：
       - 新增历史项降级：`compaction` / `compaction_summary`（有摘要转 `[Compacted context]` 用户消息，无摘要静默跳过）、`item_reference`（静默跳过悬空引用）、`shell_call` / `local_shell_call`（降级为 `function_call(name="shell")`）、`shell_call_output` / `local_shell_call_output`（格式化 `stdout`/`stderr`/`exit_code`/`timeout` 后降级为 `function_call_output`）、`apply_patch_call` / `apply_patch_call_output`（降级为 `apply_patch` 调用与输出）。**特意保留未知 `input[].type` 不降级**，确保非法测试夹具（如 `unrecognized_gateway_fixture`）仍按契约返回 400。
       - `normalize_responses_tool_choice`：自动将 CC Switch 透传的 Anthropic 风格 `{"type": "auto"|"any"|"required"|"none"|"tool"}` 转为 Responses 格式；当 `tools` 为空或缺失时，除 `"none"` 外一律移除 `tool_choice`；当 `tools` 非空且指定了函数名时，支持顶层、`functions.` 前缀、`ns.fn` 点号路径及唯一命名空间成员解析，若工具已失效/不存在则自动降级为 `"auto"`；过滤 `allowed_tools` 中不存在的函数引用并在为空时降级为 `"auto"`。
       - 当设置 `top_logprobs` 时，自动向 `include` 补齐 `"message.output_text.logprobs"`。
     - **`/v1/messages` (`normalize_messages`)**：
       - 在保留 Claude `thinking.signature` 补空、`tool_addition`、`tool_reference`、`defer_loading` 激活逻辑基础上，新增 OpenAI 风格 `tool_choice`（字符串 `"auto"`/`"none"`/`"required"` 及 `{"type": "function", ...}`）向 Anthropic 结构的自动转换；无 `tools` 时自动剥离非 `none` 的 `tool_choice`；锁定的 `tool` 不在 `tools`（且无 `mcp_toolset`）时自动降级为 `{"type": "auto"}`。
     - **`/v1/chat/completions` (`normalize_chat`)**：
       - `stream` 为 `false` 或省略时自动剥离残留 `stream_options`；
       - 传入 `top_logprobs` 时自动开启 `logprobs: true`；
       - `min_tokens` 大于 `max_completion_tokens`/`max_tokens` 时自动钳制；
       - 互转 Anthropic / Responses 平铺 `tool_choice` 结构；综合检查顶层 `tools` 与 `system`/`developer` 消息内动态 `tools`，无工具时剥离非 `"none"` 的 `tool_choice`，工具名失效时降级为 `"auto"`。
6. **`serve/rust/miv-gateway/src/inference.rs`**
   - `smg_request_body`：`/v1/messages` 未传 `max_tokens` 时的 SMG 校验占位值由 `4096` 提升至 `32768`。
   - `ChatParams`：新增 `best_effort_json` 与 `schema_hint` 字段并透传至 `MivChatRequestParams`；`default_max_tokens` 统一设为 `0` 交由 C++ 按模型上限解析。
   - `responses_input_to_messages`：新增 `extract_reasoning_item_text` 与 `decode_smg_reasoning_blob`（支持 `content[].text` 与 `smg-reasoning-v1.` Base64 载荷），并将连续的 `reasoning`、`assistant` 文本消息与 `function_call`/`custom_tool_call` 合并进同一个 `assistant` 消息对象；`text_of_parts` 补充兼容 `refusal` 文本提取。
7. **`serve/rust/miv-gateway/src/scheduler.rs`**
   - `MivScheduler::generate` & `submit_tokens`：当 `LlgConstraint::compile` 失败且 `strict_json_schema_policy != "reject"` 时，不再抛 400，而是置 `best_effort_json = true`、注入 `schema_hint` 并在响应头写入 `x-miv-structured-output-mode: best_effort_unconstrained`。注意：语法层面非法的 `response_format`（如 `strict: "true"`、`strict: 1`、缺少 `schema` 对象）仍由入口 `validate_structured_format` 拦截返回 400，不破坏既有契约。
   - `MivQwenToolParser`：`trailing_marker_prefix_len` 同时驻留 `<tool_call>` 与 `<function=` 的跨 chunk 残缺前缀；当流中直接出现合法裸 `<function=NAME>`（无 `<tool_call>`）时自动补齐 `<tool_call>` 转入 XML 解析器。

### 2.3 Vendored SMG 协议与工具解析层（`third_party/sgl-model-gateway`）

8. **`third_party/sgl-model-gateway/crates/tool_parser/src/parsers/helpers.rs`**
   - 新增 `resolve_declared_tool_name(tools, raw_name)`（精确匹配 → 剥离 `functions.` 前缀 → 唯一 `*.raw_name` 命名空间后缀匹配），并在 `param_types_for_function` 中复用以确保命名空间工具也能获得准确的 JSON Schema 参数类型强转（如数字外观的 `string` 保持字符串）。
9. **`third_party/sgl-model-gateway/crates/tool_parser/src/parsers/qwen_xml.rs`**
   - `parse_xml_format` 与 `parse_incremental` 统一通过 `resolve_declared_tool_name` 归一化函数名；移除 `parse_incremental` 中 `tool_indices.contains_key` 的失败丢弃分支——即便模型调用了未声明工具（如 Windows 下调 `read_file`），也结构化吐出 `ToolCallItem` 交由客户端返回工具错误，彻底根除截掉 `<tool_call>` 后裸露 XML 的问题。
   - 新增 `bare_extractor`、无 `</tool_call>` 紧邻下一调用的 `</function>` 边界闭合，以及 `take_unstreamed_normal_text` 尾部清理。
10. **`third_party/sgl-model-gateway/crates/protocols/src/responses.rs`**
    - 移除请求工具定义结构（`NamespaceToolDef`、`FunctionTool`、`FileSearchTool`、`CustomTool`、`McpTool`、`WebSearchPreviewTool`、`WebSearchTool`、`WebSearchFilters`）上的 `#[serde(deny_unknown_fields)]`。**审计注意**：特意保留了 `McpToolFilter`、`RequireApprovalRules`、`RequireApprovalFilter` 上的 `#[serde(deny_unknown_fields)]`，因为它们处于 `#[serde(untagged)]` 枚举中，依赖字段约束区分变体。（已全局检索确认 `chat.rs`、`messages.rs`、`common.rs` 中无 `deny_unknown_fields`。）
    - `validate_conversation_id`：放宽必须以 `conv_` 开头的限制，允许非空且仅含字母数字及 `_`、`-`、`.`、`:` 的会话 ID（兼容 CC Switch / 第三方客户端传入的 UUID）。
    - `validate_input_item`：放行空的 `Message.content`、`SimpleInputMessage.content` 与 `CustomToolCallOutput.output`。

### 2.4 新增回归测试

11. **Rust 单元测试**
    - `serve/rust/miv-gateway/src/compat.rs`：测试无工具压缩轮次剥离全部非 `none` 形态 `tool_choice`、失效锁定工具降级、`compaction`/`shell_call`/`apply_patch_call` 降级、`/v1/chat/completions` 与 `/v1/messages` 代理异常参数归一化。
    - `serve/rust/miv-gateway/src/inference.rs`：测试 `[reasoning, message, function_call]` 单轮合并、`smg-reasoning-v1.` 解码、`FunctionTool` 额外字段（`defer_loading`、`cache_control`）与非 `conv_` ID 校验通过。
    - `serve/rust/miv-gateway/src/scheduler.rs`：复现 Windows 路径 `C:\codex\unraid_strings.txt` 下未声明 `<function=read_file>`、`workspace.read_file` 命名空间匹配及无 `<tool_call>` 裸 `<function=read_file>` 的流式与完整解析。
12. **C++ 端到端测试（`serve/tests/serve_e2e_tests.cpp`）**
    - 新增并接入 `test_codex_claude_high_compat_e2e()`：端到端验证 64K 模型缺省 `max_output_tokens` / `max_tokens` 解析为 `32768`、`/v1/responses` `instructions` 实际进入模型 Prompt 且与 `/v1/responses/input_tokens` 严格一致、压缩轮次无工具 `tool_choice` 不报 400、复杂历史与失效 `tool_choice` 返回 200，以及前瞻正则 Schema 自动降级返回 `X-MIV-Structured-Output-Mode: best_effort_unconstrained`。

---

## 3. 建议 Antigravity 重点审计的检查点（Audit Checklist）

请 Antigravity 审计时重点核查以下边界与多 App（CC Switch / Codex App / Claude Code CLI / DSH）交互细节：

1. **构建与全量 E2E 回归执行**
   - 上一轮沙盒执行 Cargo 时因客户端连接目录的备份快照体积限制被中止（中止前 `openai-protocol` 与 `tool-parser` 已零警告编译通过，但 `miv-gateway` 与 `build/release`、`build/miv-app` 尚未完成最终链接）。请在本地直接运行：
     ```bash
     RUSTFLAGS="-C link-arg=-Wl,-undefined,dynamic_lookup" cargo test --manifest-path serve/rust/miv-gateway/Cargo.toml --lib
     cmake --build build/release --target ninfer-metal-serve omlx_m5_serve_e2e -j 8
     ctest --test-dir build/release -R omlx_m5_serve_e2e --output-on-failure
     ```
   - 如用户通过 `miv-app` 启动后端，请同步更新 `build/miv-app` 下的 `ninfer-metal-serve`。
2. **`third_party/sgl-model-gateway` 内部自带单测同步检查**
   - 如果后续需要在 `third_party/sgl-model-gateway` 子工作区内单独跑 `cargo test -p openai-protocol -p tool-parser`，需检查 SMG 上游自带单测中是否有专门断言旧版严格报错的用例（例如断言非 `conv_` ID 必败、断言空 `Message.content` 必败、或断言 `qwen_xml` 遇到未知函数名时不输出 `calls`），若有请同步更新上游单测预期。
3. **CC Switch / DSH 在 `/v1/messages` 与 `/v1/chat/completions` 的更多边缘载荷审计**
   - **Anthropic `thinking` 字段变体**：当前 `inference.rs:smg_request_body` 已剥离无 `type` 的空 `{"thinking": {}}`。请核查 CC Switch 或 DSH 是否会向 `/v1/messages` 发送 `{"thinking": {"type": "enabled", "budget_tokens": 0}}` 或 `max_tokens < budget_tokens`（可检查 `third_party/sgl-model-gateway/crates/protocols/src/messages.rs` 对 `ThinkingConfig` 的反序列化约束是否会拒收）。
   - **DSH / 第三方客户端空消息与 `null` 字段**：核查 DSH 调用 `/v1/chat/completions` 或 `/v1/messages` 时，是否会出现 `messages` 中某条历史消息 `content: []`（空数组）、`stop: ""`（空字符串停止词）或 `temperature: null` / `max_tokens: null` 的情况，确认 SMG 的 `ChatCompletionRequest` / `CreateMessageRequest` 是否全部容忍。
   - **裸 `<function=...>` 误触发边界**：`scheduler.rs` 中 `MivQwenToolParser` 仅在 `tools` 启用且 `tool_choice != "none"` 时由 SMG 挂载；当模型在普通代码讲解中（恰好带启用工具）输出类似 `<function=foo>` 字面量时，核查是否需要进一步要求其后跟随换行/`<parameter=`/`</function>`，或当前标识符字符集校验已满足安全边界。
   - **`previous_response_id` 链式回放下的 `instructions` 继承**：当前 `ChatParams::from_request` 从当轮请求体读取 `instructions`；请核查 Codex App 在使用 `previous_response_id` 续写且当轮省略 `instructions` 时，是否需要从 `chain.responses` 首轮存储记录中回填 `instructions`。
