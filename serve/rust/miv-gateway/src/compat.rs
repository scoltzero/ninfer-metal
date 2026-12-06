//! Wire compatibility for the embedded (local-worker) SMG routes.
use serde_json::{json, Value};

use crate::{
    ffi::StructuredError,
    inference::{CHAT_PATH, MESSAGES_PATH, RESPONSES_PATH},
};

fn invalid(param: &str, message: impl Into<String>) -> StructuredError {
    StructuredError {
        http_status: 400,
        error_type: "invalid_request_error".into(),
        error_code: "unsupported_gateway_input".into(),
        error_param: param.into(),
        message: message.into(),
        retry_after_1s: false,
    }
}

fn kind(value: &Value) -> &str {
    value.get("type").and_then(Value::as_str).unwrap_or("")
}

fn append_tool(tools: &mut Vec<Value>, tool: Value) {
    let key = (kind(&tool), tool.get("name").and_then(Value::as_str));
    if key.1.is_some() {
        if let Some(old) = tools
            .iter_mut()
            .find(|t| (kind(t), t.get("name").and_then(Value::as_str)) == key)
        {
            if kind(old) == "namespace" {
                if let (Some(existing), Some(incoming)) = (
                    old.get_mut("tools").and_then(Value::as_array_mut),
                    tool.get("tools").and_then(Value::as_array),
                ) {
                    for member in incoming {
                        append_tool(existing, member.clone());
                    }
                    return;
                }
            }
            *old = tool;
            return;
        }
    }
    tools.push(tool);
}

fn reference_name(value: &Value) -> Option<&str> {
    value
        .get("tool_name")
        .or_else(|| value.get("name"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

/// Lower client history and lenient cross-client protocol quirks into the local
/// protocol before either token counting or generation.
pub fn normalize(path: &str, body: &mut Value) -> Result<bool, StructuredError> {
    if !body.is_object() {
        return Ok(false);
    }
    match path {
        RESPONSES_PATH => normalize_responses(body),
        MESSAGES_PATH => normalize_messages(body),
        CHAT_PATH => normalize_chat(body),
        _ => Ok(false),
    }
}

fn format_shell_output_chunks(output: &Value) -> String {
    match output {
        Value::String(s) => s.clone(),
        Value::Array(chunks) => {
            let mut parts = Vec::new();
            for chunk in chunks {
                if let Some(s) = chunk.as_str() {
                    if !s.is_empty() {
                        parts.push(s.to_string());
                    }
                    continue;
                }
                let stdout = chunk.get("stdout").and_then(Value::as_str).unwrap_or("");
                let stderr = chunk.get("stderr").and_then(Value::as_str).unwrap_or("");
                let mut piece = String::new();
                if !stdout.is_empty() {
                    piece.push_str(stdout);
                }
                if !stderr.is_empty() {
                    if !piece.is_empty() {
                        piece.push('\n');
                    }
                    piece.push_str("[stderr]\n");
                    piece.push_str(stderr);
                }
                if let Some(exit_code) = chunk
                    .pointer("/outcome/exit_code")
                    .and_then(Value::as_i64)
                    .filter(|&c| c != 0)
                {
                    if !piece.is_empty() {
                        piece.push('\n');
                    }
                    piece.push_str(&format!("[exit_code: {exit_code}]"));
                } else if chunk.pointer("/outcome/type").and_then(Value::as_str) == Some("timeout")
                {
                    if !piece.is_empty() {
                        piece.push('\n');
                    }
                    piece.push_str("[timeout]");
                }
                if !piece.is_empty() {
                    parts.push(piece);
                }
            }
            parts.join("\n")
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn responses_function_exists(tools: &[Value], name: &str, namespace: Option<&str>) -> Option<(String, Option<String>)> {
    if let Some(ns) = namespace.filter(|s| !s.is_empty()) {
        let found = tools.iter().any(|t| {
            kind(t) == "namespace"
                && t.get("name").and_then(Value::as_str) == Some(ns)
                && t.get("tools")
                    .and_then(Value::as_array)
                    .is_some_and(|members| {
                        members.iter().any(|m| {
                            matches!(kind(m), "function" | "custom")
                                && m.get("name").and_then(Value::as_str) == Some(name)
                        })
                    })
        });
        if found {
            return Some((name.to_string(), Some(ns.to_string())));
        }
    }

    // Exact top-level function/custom tool match.
    if tools.iter().any(|t| {
        matches!(kind(t), "function" | "custom")
            && t.get("name").and_then(Value::as_str) == Some(name)
    }) {
        return Some((name.to_string(), None));
    }

    // Dotted `ns.fn` reference against a declared namespace.
    if let Some((ns, bare)) = name.split_once('.') {
        if ns == "functions"
            && tools.iter().any(|t| {
                matches!(kind(t), "function" | "custom")
                    && t.get("name").and_then(Value::as_str) == Some(bare)
            })
        {
            return Some((bare.to_string(), None));
        }
        if let Some(resolved) = responses_function_exists(tools, bare, Some(ns)) {
            return Some(resolved);
        }
    }

    // Bare name matching a unique namespace member.
    let mut ns_matches = Vec::new();
    for t in tools {
        if kind(t) == "namespace" {
            if let (Some(ns), Some(members)) = (
                t.get("name").and_then(Value::as_str),
                t.get("tools").and_then(Value::as_array),
            ) {
                if members.iter().any(|m| {
                    matches!(kind(m), "function" | "custom")
                        && m.get("name").and_then(Value::as_str) == Some(name)
                }) {
                    ns_matches.push(ns.to_string());
                }
            }
        }
    }
    if ns_matches.len() == 1 {
        return Some((name.to_string(), ns_matches.pop()));
    }
    None
}

fn normalize_responses_tool_choice(body: &mut Value) -> bool {
    let mut changed = false;
    let has_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|t| !t.is_empty());

    // Translate Anthropic/Chat-style `tool_choice` shapes forwarded by local proxies (e.g. CC Switch).
    if let Some(tc) = body.get("tool_choice").cloned() {
        let translated = match &tc {
            Value::Object(map) => match map.get("type").and_then(Value::as_str) {
                Some("auto") => Some(json!("auto")),
                Some("any" | "required") => Some(json!("required")),
                Some("none") => Some(json!("none")),
                Some("tool") => map
                    .get("name")
                    .and_then(Value::as_str)
                    .map(|n| json!({"type": "function", "name": n})),
                _ => None,
            },
            _ => None,
        };
        if let Some(next_tc) = translated {
            body["tool_choice"] = next_tc;
            changed = true;
        }
    }

    let Some(tc) = body.get("tool_choice").cloned() else {
        return changed;
    };
    if tc.is_null() {
        body.as_object_mut().unwrap().remove("tool_choice");
        return true;
    }

    let is_none_choice = tc.as_str() == Some("none");
    if !has_tools {
        // Compaction & tool-less turns frequently inherit `tool_choice` ("auto", "required",
        // or a pinned tool) from client/proxy templates. Only `"none"` is valid without tools.
        if !is_none_choice {
            body.as_object_mut().unwrap().remove("tool_choice");
            changed = true;
        }
        return changed;
    }

    let tools = body.get("tools").and_then(Value::as_array).unwrap().clone();
    if let Some(obj) = tc.as_object() {
        match obj.get("type").and_then(Value::as_str) {
            Some("function") => {
                let raw_name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .or_else(|| obj.pointer("/function/name").and_then(Value::as_str));
                let raw_ns = obj.get("namespace").and_then(Value::as_str);
                if let Some(name) = raw_name {
                    if let Some((canon_name, canon_ns)) =
                        responses_function_exists(&tools, name, raw_ns)
                    {
                        let mut next = json!({"type": "function", "name": canon_name});
                        if let Some(ns) = canon_ns {
                            next["namespace"] = Value::String(ns);
                        }
                        if next != tc {
                            body["tool_choice"] = next;
                            changed = true;
                        }
                    } else {
                        body["tool_choice"] = json!("auto");
                        changed = true;
                    }
                } else {
                    body["tool_choice"] = json!("auto");
                    changed = true;
                }
            }
            Some("allowed_tools") => {
                let mode_ok = matches!(
                    obj.get("mode").and_then(Value::as_str),
                    Some("auto" | "required")
                );
                if !mode_ok {
                    body["tool_choice"]["mode"] = json!("auto");
                    changed = true;
                }
                if let Some(refs) = body
                    .pointer_mut("/tool_choice/tools")
                    .and_then(Value::as_array_mut)
                {
                    let before = refs.len();
                    refs.retain(|r| {
                        if kind(r) != "function" {
                            return true;
                        }
                        r.get("name")
                            .and_then(Value::as_str)
                            .and_then(|n| responses_function_exists(&tools, n, None))
                            .is_some()
                    });
                    if refs.len() != before {
                        changed = true;
                    }
                    if refs.is_empty() {
                        body["tool_choice"] = json!("auto");
                        changed = true;
                    }
                }
            }
            _ => {}
        }
    }
    changed
}

fn normalize_responses(body: &mut Value) -> Result<bool, StructuredError> {
    let mut changed = false;
    let mut discovered = Vec::new();
    if let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) {
        let mut next = Vec::with_capacity(items.len());
        for (index, mut item) in std::mem::take(items).into_iter().enumerate() {
            let fail = |message| invalid(&format!("input[{index}]"), message);
            match kind(&item) {
                "additional_tools" | "tool_search_output" => {
                    let inline = kind(&item) == "additional_tools";
                    let tools = item
                        .get("tools")
                        .and_then(Value::as_array)
                        .ok_or_else(|| fail("Expected a tools array"))?;
                    for tool in tools {
                        let default_namespace = inline
                            && kind(tool) == "namespace"
                            && tool.get("name").and_then(Value::as_str) == Some("functions");
                        if default_namespace && !tool.get("tools").is_some_and(Value::is_array) {
                            return Err(fail("Expected a namespace tools array"));
                        }
                        discovered.push((default_namespace, tool.clone()));
                    }
                    changed = true;
                    continue;
                }
                "tool_search_call" | "web_search_call" | "item_reference" => {
                    // Historical search calls and dangling item references have no local prompt role.
                    changed = true;
                    continue;
                }
                "compaction" | "compaction_summary" => {
                    let summary_text = item
                        .get("summary")
                        .or_else(|| item.get("content"))
                        .and_then(|v| match v {
                            Value::String(s) => Some(s.clone()),
                            Value::Array(parts) => {
                                let joined: String = parts
                                    .iter()
                                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                                    .collect::<Vec<_>>()
                                    .join("\n");
                                (!joined.is_empty()).then_some(joined)
                            }
                            _ => None,
                        })
                        .filter(|s| !s.trim().is_empty());
                    changed = true;
                    if let Some(text) = summary_text {
                        item = json!({
                            "type": "message",
                            "role": "user",
                            "content": format!("[Compacted context]\n{text}")
                        });
                    } else {
                        continue;
                    }
                }
                "shell_call" | "local_shell_call" => {
                    let call_id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("call_shell")
                        .to_string();
                    let args = item
                        .get("action")
                        .map(|a| a.to_string())
                        .unwrap_or_else(|| "{}".to_string());
                    item = json!({
                        "type": "function_call",
                        "call_id": call_id,
                        "name": "shell",
                        "arguments": args,
                    });
                    changed = true;
                }
                "shell_call_output" | "local_shell_call_output" => {
                    let call_id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("call_shell")
                        .to_string();
                    let out_str = item
                        .get("output")
                        .map(format_shell_output_chunks)
                        .unwrap_or_default();
                    item = json!({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": out_str,
                    });
                    changed = true;
                }
                "apply_patch_call" => {
                    let call_id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("call_patch")
                        .to_string();
                    let args = item
                        .get("operation")
                        .map(|op| op.to_string())
                        .unwrap_or_else(|| "{}".to_string());
                    item = json!({
                        "type": "function_call",
                        "call_id": call_id,
                        "name": "apply_patch",
                        "arguments": args,
                    });
                    changed = true;
                }
                "apply_patch_call_output" => {
                    let call_id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("call_patch")
                        .to_string();
                    let out_str = item
                        .get("output")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    item = json!({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": out_str,
                    });
                    changed = true;
                }
                "agent_message" => {
                    let author = item
                        .get("author")
                        .and_then(Value::as_str)
                        .ok_or_else(|| fail("Agent message requires an author"))?;
                    let recipient = item
                        .get("recipient")
                        .and_then(Value::as_str)
                        .ok_or_else(|| fail("Agent message requires a recipient"))?;
                    let parts = item
                        .get("content")
                        .and_then(Value::as_array)
                        .ok_or_else(|| fail("Agent message requires content parts"))?;
                    let content = parts
                        .iter()
                        .map(|p| {
                            (kind(p) == "input_text")
                                .then(|| p.get("text").and_then(Value::as_str))
                                .flatten()
                                .ok_or_else(|| {
                                    fail("Local models only support plaintext agent messages")
                                })
                        })
                        .collect::<Result<Vec<_>, _>>()?
                        .join("\n");
                    item = json!({"type":"message","role":"user","content":format!("[Agent message from {author} to {recipient}]\n{content}")});
                    changed = true;
                }
                "function_call_output" if item.get("call_id").is_none_or(Value::is_null) => {
                    // No matching call can be reconstructed. Preserve the result as data,
                    // without making up a call ID or creating an orphan tool message.
                    let name = qualified_name(&item).unwrap_or_else(|| "tool".into());
                    let output = item
                        .get("output")
                        .ok_or_else(|| fail("Missing tool output"))?;
                    let content = match output {
                        Value::String(text) => {
                            Value::String(format!("[tool_output {name}]\n{text}"))
                        }
                        Value::Array(parts) => {
                            let mut parts = parts.clone();
                            parts.insert(0, json!({"type":"input_text","text":format!("[tool_output {name}]\n")}));
                            Value::Array(parts)
                        }
                        _ => return Err(fail("Tool output must be text or content parts")),
                    };
                    item = json!({"type":"message","role":"user","content":content});
                    changed = true;
                }
                _ => {}
            }
            next.push(item);
        }
        *items = next;
    }
    if !discovered.is_empty() {
        let slot = body
            .as_object_mut()
            .unwrap()
            .entry("tools")
            .or_insert_with(|| json!([]));
        if slot.is_null() {
            *slot = json!([]);
        }
        let tools = slot
            .as_array_mut()
            .ok_or_else(|| invalid("tools", "Expected a tools array"))?;
        let explicit_functions = tools.iter().any(|t| {
            kind(t) == "namespace" && t.get("name").and_then(Value::as_str) == Some("functions")
        });
        for (default_namespace, tool) in discovered {
            if default_namespace && !explicit_functions {
                for member in tool["tools"].as_array().unwrap() {
                    append_tool(tools, member.clone());
                }
            } else {
                append_tool(tools, tool);
            }
        }
    }

    if normalize_responses_tool_choice(body) {
        changed = true;
    }

    // Auto-satisfy `top_logprobs` include requirement instead of rejecting with HTTP 400.
    if body.get("top_logprobs").is_some_and(|v| !v.is_null()) {
        let include = body
            .as_object_mut()
            .unwrap()
            .entry("include")
            .or_insert_with(|| json!([]));
        if include.is_null() {
            *include = json!([]);
        }
        if let Some(arr) = include.as_array_mut() {
            const LOGPROBS_INCLUDE: &str = "message.output_text.logprobs";
            if !arr.iter().any(|v| v.as_str() == Some(LOGPROBS_INCLUDE)) {
                arr.push(json!(LOGPROBS_INCLUDE));
                changed = true;
            }
        }
    }

    Ok(changed)
}

fn normalize_messages(body: &mut Value) -> Result<bool, StructuredError> {
    let mut changed = false;
    let mut activated = Vec::new();
    let mut definitions = Vec::new();
    if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
        for (i, message) in messages.iter_mut().enumerate() {
            if let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) {
                for (j, part) in parts.iter_mut().enumerate() {
                    let fail = |message| invalid(&format!("messages[{i}].content[{j}]"), message);
                    match kind(part) {
                        "thinking" if part.get("signature").is_none_or(Value::is_null) => {
                            part["signature"] = json!("");
                            changed = true;
                        }
                        "tool_addition" => {
                            let tool = part
                                .get("tool")
                                .filter(|t| t.is_object())
                                .ok_or_else(|| fail("Missing tool declaration"))?;
                            let name = reference_name(tool)
                                .ok_or_else(|| fail("Tool declaration requires a name"))?
                                .to_owned();
                            if tool.get("input_schema").is_some() {
                                definitions.push(json!({"name":name,"description":tool.get("description"),"input_schema":tool.get("input_schema")}));
                            }
                            activated.push(name.clone());
                            let cache = part.get("cache_control").cloned();
                            *part =
                                json!({"type":"text","text":format!("[Tool available: {name}]")});
                            if let Some(cache) = cache {
                                part["cache_control"] = cache;
                            }
                            changed = true;
                        }
                        "tool_result" => {
                            if let Some(results) =
                                part.get_mut("content").and_then(Value::as_array_mut)
                            {
                                for result in results {
                                    if kind(result) != "tool_reference" {
                                        continue;
                                    }
                                    let name = reference_name(result)
                                        .ok_or_else(|| fail("Tool reference requires a name"))?
                                        .to_owned();
                                    activated.push(name.clone());
                                    let cache = result.get("cache_control").cloned();
                                    *result = json!({"type":"text","text":format!("[Tool reference: {name}]")});
                                    if let Some(cache) = cache {
                                        result["cache_control"] = cache;
                                    }
                                    changed = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    if !definitions.is_empty() {
        let slot = body
            .as_object_mut()
            .unwrap()
            .entry("tools")
            .or_insert_with(|| json!([]));
        if slot.is_null() {
            *slot = json!([]);
        }
        let tools = slot
            .as_array_mut()
            .ok_or_else(|| invalid("tools", "Expected a tools array"))?;
        for t in definitions {
            append_tool(tools, t);
        }
    }
    if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
        for t in tools {
            if t.get("name")
                .and_then(Value::as_str)
                .is_some_and(|n| activated.iter().any(|a| a == n))
                && t.get("defer_loading").and_then(Value::as_bool) == Some(true)
            {
                t["defer_loading"] = json!(false);
                changed = true;
            }
        }
    }

    // Normalize OpenAI-style `tool_choice` forwarded to `/v1/messages` and drop/downgrade invalid choices.
    if let Some(tc) = body.get("tool_choice").cloned() {
        let translated = match &tc {
            Value::String(s) => match s.as_str() {
                "auto" => Some(json!({"type": "auto"})),
                "none" => Some(json!({"type": "none"})),
                "required" | "any" => Some(json!({"type": "any"})),
                _ => None,
            },
            Value::Object(map) if map.get("type").and_then(Value::as_str) == Some("function") => {
                map.get("name")
                    .and_then(Value::as_str)
                    .or_else(|| tc.pointer("/function/name").and_then(Value::as_str))
                    .map(|n| json!({"type": "tool", "name": n}))
            }
            _ => None,
        };
        if let Some(next_tc) = translated {
            body["tool_choice"] = next_tc;
            changed = true;
        }
    }
    if let Some(tc) = body.get("tool_choice").cloned() {
        if tc.is_null() {
            body.as_object_mut().unwrap().remove("tool_choice");
            changed = true;
        } else {
            let has_tools = body
                .get("tools")
                .and_then(Value::as_array)
                .is_some_and(|t| !t.is_empty());
            let tc_type = kind(&tc);
            if !has_tools {
                if tc_type != "none" {
                    body.as_object_mut().unwrap().remove("tool_choice");
                    changed = true;
                }
            } else if tc_type == "tool" {
                let target_name = tc.get("name").and_then(Value::as_str).unwrap_or("");
                let exists = body
                    .get("tools")
                    .and_then(Value::as_array)
                    .is_some_and(|tools| {
                        tools.iter().any(|t| {
                            t.get("name").and_then(Value::as_str) == Some(target_name)
                                || kind(t) == "mcp_toolset"
                        })
                    });
                if !exists {
                    body["tool_choice"] = json!({"type": "auto"});
                    changed = true;
                }
            }
        }
    }

    Ok(changed)
}

fn normalize_chat(body: &mut Value) -> Result<bool, StructuredError> {
    let mut changed = false;

    // 1. Drop `stream_options` when `stream` is false/omitted so SMG doesn't reject template payloads.
    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if !is_stream && body.get("stream_options").is_some() {
        body.as_object_mut().unwrap().remove("stream_options");
        changed = true;
    }

    // 2. Auto-enable `logprobs: true` when `top_logprobs` is supplied.
    if body.get("top_logprobs").is_some_and(|v| !v.is_null())
        && !body.get("logprobs").and_then(Value::as_bool).unwrap_or(false)
    {
        body["logprobs"] = json!(true);
        changed = true;
    }

    // 3. Clamp `min_tokens` if it exceeds `max_completion_tokens` / `max_tokens`.
    let max_tok = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_i64);
    if let (Some(min_tok), Some(max_tok)) =
        (body.get("min_tokens").and_then(Value::as_i64), max_tok)
    {
        if max_tok > 0 && min_tok > max_tok {
            body["min_tokens"] = json!(max_tok);
            changed = true;
        }
    }

    // 4. Normalize cross-protocol `tool_choice` and missing-tools / missing-function edge cases.
    if let Some(tc) = body.get("tool_choice").cloned() {
        let translated = match &tc {
            Value::Object(map) => match map.get("type").and_then(Value::as_str) {
                Some("auto") => Some(json!("auto")),
                Some("any" | "required") => Some(json!("required")),
                Some("none") => Some(json!("none")),
                Some("tool") => map
                    .get("name")
                    .and_then(Value::as_str)
                    .map(|n| json!({"type": "function", "function": {"name": n}})),
                Some("function") if !map.contains_key("function") => map
                    .get("name")
                    .and_then(Value::as_str)
                    .map(|n| json!({"type": "function", "function": {"name": n}})),
                _ => None,
            },
            _ => None,
        };
        if let Some(next_tc) = translated {
            body["tool_choice"] = next_tc;
            changed = true;
        }
    }

    if let Some(tc) = body.get("tool_choice").cloned() {
        if tc.is_null() {
            body.as_object_mut().unwrap().remove("tool_choice");
            changed = true;
        } else {
            let has_top_tools = body
                .get("tools")
                .and_then(Value::as_array)
                .is_some_and(|t| !t.is_empty());
            let has_msg_tools = body
                .get("messages")
                .and_then(Value::as_array)
                .is_some_and(|msgs| {
                    msgs.iter().any(|m| {
                        matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer"))
                            && m.get("tools")
                                .and_then(Value::as_array)
                                .is_some_and(|t| !t.is_empty())
                    })
                });
            let has_tools = has_top_tools || has_msg_tools;
            let is_none = tc.as_str() == Some("none");
            if !has_tools {
                if !is_none {
                    body.as_object_mut().unwrap().remove("tool_choice");
                    changed = true;
                }
            } else if let Some(fn_name) = tc.pointer("/function/name").and_then(Value::as_str) {
                let exists_top = body
                    .get("tools")
                    .and_then(Value::as_array)
                    .is_some_and(|tools| {
                        tools.iter().any(|t| {
                            t.pointer("/function/name").and_then(Value::as_str) == Some(fn_name)
                        })
                    });
                if !exists_top && !has_msg_tools {
                    body["tool_choice"] = json!("auto");
                    changed = true;
                }
            }
        }
    }

    Ok(changed)
}

pub fn qualified_name(tool: &Value) -> Option<String> {
    let name = tool.get("name").and_then(Value::as_str)?;
    Some(
        match tool
            .get("namespace")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            Some(namespace) => format!("{namespace}.{name}"),
            None => name.to_string(),
        },
    )
}

/// Keep the model's chat tool names in sync with SMG's Responses conversion.
pub fn responses_tools_to_openai(tools: &[Value]) -> Value {
    fn function(t: &Value, namespace: Option<&str>) -> Option<Value> {
        let name = t.get("name").and_then(Value::as_str)?;
        let parameters = match kind(t) {
            "function" => t
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({"type":"object"})),
            "custom" => {
                json!({"type":"object","properties":{"input":{"type":"string","description":"The raw payload to pass to this custom tool."}},"required":["input"],"additionalProperties":false})
            }
            _ => return None,
        };
        let name = namespace.map_or_else(|| name.to_string(), |ns| format!("{ns}.{name}"));
        Some(
            json!({"type":"function","function":{"name":name,"description":t.get("description"),"parameters":parameters}}),
        )
    }
    let mut out = Vec::new();
    for tool in tools {
        if kind(tool) == "namespace" {
            if let (Some(ns), Some(members)) = (
                tool.get("name").and_then(Value::as_str),
                tool.get("tools").and_then(Value::as_array),
            ) {
                out.extend(
                    members
                        .iter()
                        .filter_map(|member| function(member, Some(ns))),
                );
            }
        } else if let Some(tool) = function(tool, None) {
            out.push(tool);
        }
    }
    Value::Array(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_codex_history_and_retains_tool_identity() {
        let schema = json!({"type":"object","properties":{"file":{"type":"string"}}});
        let mut body = json!({"tools":[],"tool_choice":"auto","input":[
            {"type":"additional_tools","tools":[
                {"type":"namespace","name":"functions","description":"Default Codex namespace","tools":[
                    {"type":"function","name":"read_file","parameters":schema}]}]},
            {"type":"tool_search_output","tools":[
                {"type":"namespace","name":"workspace","description":"Discovered","tools":[
                    {"type":"custom","name":"apply_text"}]}]},
            {"type":"agent_message","author":"parent","recipient":"child","content":[{"type":"input_text","text":"Read the fixture"}]},
            {"type":"function_call_output","name":"read_file","output":"MARKER"}
        ]});
        assert!(normalize(RESPONSES_PATH, &mut body).unwrap());
        assert_eq!(body["tools"][0]["name"], "read_file");
        assert_eq!(body["tool_choice"], "auto");
        assert!(body["input"][0]["content"]
            .as_str()
            .unwrap()
            .contains("Read the fixture"));
        assert!(body["input"][1]["content"]
            .as_str()
            .unwrap()
            .contains("MARKER"));
        let tools = responses_tools_to_openai(body["tools"].as_array().unwrap());
        assert_eq!(tools[0]["function"]["parameters"], schema);
        assert_eq!(tools[1]["function"]["name"], "workspace.apply_text");
        assert_eq!(
            tools[1]["function"]["parameters"]["required"],
            json!(["input"])
        );
    }

    #[test]
    fn strips_non_none_tool_choice_when_tools_absent_for_compaction() {
        for choice in [
            json!("auto"),
            json!("required"),
            json!({"type": "auto"}),
            json!({"type": "any"}),
            json!({"type": "function", "name": "exec_command"}),
            json!({"type": "tool", "name": "exec_command"}),
        ] {
            let mut body = json!({"input": "compact this thread", "tool_choice": choice, "tools": []});
            assert!(normalize(RESPONSES_PATH, &mut body).unwrap());
            assert!(body.get("tool_choice").is_none());
        }
        // Explicit `"none"` remains valid without tools.
        let mut none_body = json!({"input": "hello", "tool_choice": "none", "tools": []});
        assert!(!normalize(RESPONSES_PATH, &mut none_body).unwrap());
        assert_eq!(none_body["tool_choice"], "none");
    }

    #[test]
    fn downgrades_unknown_pinned_tool_and_lowers_shell_patch_compaction() {
        let mut body = json!({
            "tools": [{"type": "function", "name": "exec_command", "parameters": {"type": "object"}}],
            "tool_choice": {"type": "function", "name": "stale_tool"},
            "input": [
                {"type": "compaction", "summary": "Earlier steps completed"},
                {"type": "shell_call", "call_id": "sh_1", "action": {"commands": ["ls"]}},
                {"type": "shell_call_output", "call_id": "sh_1", "output": [{"stdout": "a.txt", "stderr": "", "outcome": {"type": "exit", "exit_code": 0}}]},
                {"type": "apply_patch_call", "call_id": "ap_1", "operation": {"type": "delete_file", "path": "old.txt"}},
                {"type": "apply_patch_call_output", "call_id": "ap_1", "output": "deleted"}
            ]
        });
        assert!(normalize(RESPONSES_PATH, &mut body).unwrap());
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["input"][0]["type"], "message");
        assert_eq!(body["input"][1]["type"], "function_call");
        assert_eq!(body["input"][1]["name"], "shell");
        assert_eq!(body["input"][2]["type"], "function_call_output");
        assert_eq!(body["input"][2]["output"], "a.txt");
        assert_eq!(body["input"][3]["type"], "function_call");
        assert_eq!(body["input"][3]["name"], "apply_patch");
        assert_eq!(body["input"][4]["type"], "function_call_output");
    }

    #[test]
    fn preserves_claude_discovered_tools_and_thinking() {
        let mut body = json!({"tools":[{"name":"deferred","defer_loading":true,"input_schema":{"type":"object"}}],"messages":[
        {"role":"assistant","content":[{"type":"thinking","thinking":"qa","signature":null}]},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"toolu_qa","content":[{"type":"tool_reference","tool_name":"deferred"}]},
            {"type":"tool_addition","tool":{"type":"tool_reference","name":"added","input_schema":{"type":"object"}},"cache_control":{"type":"ephemeral"}}
        ]}]});
        assert!(normalize(MESSAGES_PATH, &mut body).unwrap());
        assert_eq!(body["tools"][0]["defer_loading"], false);
        assert_eq!(body["tools"][1]["name"], "added");
        assert_eq!(body["messages"][0]["content"][0]["signature"], "");
        assert_eq!(
            body["messages"][1]["content"][0]["content"][0]["text"],
            "[Tool reference: deferred]"
        );
        assert_eq!(
            body["messages"][1]["content"][1]["cache_control"]["type"],
            "ephemeral"
        );
    }

    #[test]
    fn normalizes_chat_and_messages_proxy_quirks() {
        let mut chat = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
            "stream_options": {"include_usage": true},
            "top_logprobs": 3,
            "tool_choice": {"type": "auto"}
        });
        assert!(normalize(CHAT_PATH, &mut chat).unwrap());
        assert!(chat.get("stream_options").is_none());
        assert_eq!(chat["logprobs"], true);
        assert!(chat.get("tool_choice").is_none());

        let mut msg = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": "required"
        });
        assert!(normalize(MESSAGES_PATH, &mut msg).unwrap());
        assert!(msg.get("tool_choice").is_none());
    }
}
