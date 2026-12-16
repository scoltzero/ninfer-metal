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

pub const MIV_COMPACTION_BLOB_PREFIX: &str = "miv-compact-v1.";

pub fn encode_miv_compaction_blob(summary: &str) -> String {
    use base64::Engine as _;
    format!(
        "{MIV_COMPACTION_BLOB_PREFIX}{}",
        base64::engine::general_purpose::STANDARD.encode(summary.as_bytes())
    )
}

pub fn decode_miv_compaction_blob(blob: &str) -> Option<String> {
    let payload = blob.strip_prefix(MIV_COMPACTION_BLOB_PREFIX)?.trim();
    if payload.is_empty() {
        return None;
    }
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(payload))
        .ok()?;
    let text = String::from_utf8(bytes).ok()?;
    (!text.trim().is_empty()).then_some(text)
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
                Some("shell" | "local_shell") => Some(json!({"type": "function", "name": "shell"})),
                Some("apply_patch") => Some(json!({"type": "function", "name": "apply_patch"})),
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
                    .or_else(|| tc.pointer("/function/name").and_then(Value::as_str));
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

pub(crate) fn lower_responses_compaction_item(item: &Value) -> Option<Value> {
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
    let content = if let Some(text) = summary_text {
        Some(format!("[Compacted context]\n{text}"))
    } else if let Some(enc) = item
        .get("encrypted_content")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some(decoded) = decode_miv_compaction_blob(enc) {
            Some(format!("[Compacted context]\n{decoded}"))
        } else {
            Some(
                "[Prior conversation was compacted by an external provider; encrypted state is unavailable locally.]"
                    .to_string(),
            )
        }
    } else {
        None
    };
    content.map(|text| {
        json!({
            "type": "message",
            "role": "user",
            "content": text
        })
    })
}

fn normalize_tool_call_arguments_field(obj: &mut serde_json::Map<String, Value>) -> bool {
    match obj.get("arguments") {
        None | Some(Value::Null) => {
            obj.insert("arguments".into(), Value::String("{}".into()));
            true
        }
        Some(Value::Object(_)) => {
            let s = obj["arguments"].to_string();
            obj.insert("arguments".into(), Value::String(s));
            true
        }
        Some(Value::String(s)) if s.trim().is_empty() => {
            if s != "{}" {
                obj.insert("arguments".into(), Value::String("{}".into()));
                true
            } else {
                false
            }
        }
        Some(Value::String(s)) => {
            if matches!(serde_json::from_str::<Value>(s), Ok(Value::Object(_))) {
                false
            } else {
                let wrapped = json!({ "_raw_arguments": s }).to_string();
                obj.insert("arguments".into(), Value::String(wrapped));
                true
            }
        }
        Some(other) => {
            let wrapped = json!({ "_raw_arguments": other }).to_string();
            obj.insert("arguments".into(), Value::String(wrapped));
            true
        }
    }
}

fn normalize_responses(body: &mut Value) -> Result<bool, StructuredError> {
    let mut changed = false;
    let mut discovered = Vec::new();
    if let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) {
        let mut next = Vec::with_capacity(items.len());
        for (index, mut item) in std::mem::take(items).into_iter().enumerate() {
            let fail = |message| invalid(&format!("input[{index}]"), message);
            if matches!(kind(&item), "function_call_output" | "custom_tool_call_output") {
                if let Some(out_val) = item.get("output") {
                    if out_val.is_object() {
                        item["output"] = Value::String(out_val.to_string());
                        changed = true;
                    }
                }
            }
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
                    changed = true;
                    if let Some(lowered) = lower_responses_compaction_item(&item) {
                        item = lowered;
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
            if kind(&item) == "function_call" {
                if let Some(obj) = item.as_object_mut() {
                    if normalize_tool_call_arguments_field(obj) {
                        changed = true;
                    }
                }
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

    if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
        if lower_responses_builtin_tools(tools) {
            changed = true;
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

fn lower_responses_builtin_tools(tools: &mut Vec<Value>) -> bool {
    let mut changed = false;
    let has_fn = |list: &[Value], target: &str| {
        list.iter().any(|t| {
            kind(t) == "function" && t.get("name").and_then(Value::as_str) == Some(target)
        })
    };
    let mut out = Vec::with_capacity(tools.len());
    for tool in std::mem::take(tools) {
        match kind(&tool) {
            "shell" | "local_shell" => {
                changed = true;
                if has_fn(&out, "shell") {
                    continue;
                }
                let desc = tool
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("Runs a shell command and returns its output.");
                let params = tool.get("parameters").cloned().unwrap_or_else(|| {
                    json!({
                        "type": "object",
                        "properties": {
                            "commands": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Shell commands to execute."
                            },
                            "workdir": {"type": "string"},
                            "timeout_ms": {"type": "integer"}
                        },
                        "required": ["commands"]
                    })
                });
                out.push(json!({
                    "type": "function",
                    "name": "shell",
                    "description": desc,
                    "parameters": params,
                }));
            }
            "apply_patch" => {
                changed = true;
                if has_fn(&out, "apply_patch") {
                    continue;
                }
                let desc = tool
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("Applies a file patch operation (create_file, update_file, or delete_file).");
                let params = tool.get("parameters").cloned().unwrap_or_else(|| {
                    json!({
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": ["create_file", "update_file", "delete_file"]
                            },
                            "path": {"type": "string"},
                            "diff": {"type": "string"}
                        },
                        "required": ["type", "path"]
                    })
                });
                out.push(json!({
                    "type": "function",
                    "name": "apply_patch",
                    "description": desc,
                    "parameters": params,
                }));
            }
            _ => out.push(tool),
        }
    }
    *tools = out;
    changed
}

fn decode_plaintext_document(part: &Value) -> Option<String> {
    let source = part.get("source")?.as_object()?;
    let src_type = source.get("type").and_then(Value::as_str)?;
    let decoded = match src_type {
        "text" => source.get("data").and_then(Value::as_str)?.to_string(),
        "base64" => {
            let mt = source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("");
            if !mt.trim().to_ascii_lowercase().starts_with("text/plain") {
                return None;
            }
            let b64 = source.get("data").and_then(Value::as_str)?.trim();
            use base64::Engine as _;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(b64))
                .ok()?;
            String::from_utf8_lossy(&bytes).into_owned()
        }
        _ => return None,
    };
    let title = part
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    Some(match title {
        Some(t) => format!("[{t}]\n{decoded}"),
        None => decoded,
    })
}

fn format_search_result_block(part: &Value) -> String {
    let title = part.get("title").and_then(Value::as_str).unwrap_or("");
    let source = part.get("source").and_then(Value::as_str).unwrap_or("");
    let body = part
        .get("content")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    let header = match (title.is_empty(), source.is_empty()) {
        (false, false) => format!("[Search result: {title} ({source})]"),
        (false, true) => format!("[Search result: {title}]"),
        (true, false) => format!("[Search result ({source})]"),
        (true, true) => "[Search result]".to_string(),
    };
    if body.is_empty() {
        header
    } else {
        format!("{header}\n{body}")
    }
}

fn format_web_search_tool_result_block(part: &Value) -> String {
    match part.get("content") {
        Some(Value::Array(items)) => {
            let lines: Vec<String> = items
                .iter()
                .map(|r| {
                    let title = r.get("title").and_then(Value::as_str).unwrap_or("");
                    let url = r.get("url").and_then(Value::as_str).unwrap_or("");
                    if !title.is_empty() && !url.is_empty() {
                        format!("- {title} ({url})")
                    } else if !url.is_empty() {
                        format!("- {url}")
                    } else {
                        format!("- {title}")
                    }
                })
                .collect();
            if lines.is_empty() {
                "[Web search results: none]".to_string()
            } else {
                format!("[Web search results]\n{}", lines.join("\n"))
            }
        }
        Some(Value::Object(err)) => {
            let code = err
                .get("error_code")
                .and_then(Value::as_str)
                .unwrap_or("unavailable");
            format!("[Web search error: {code}]")
        }
        _ => "[Web search results]".to_string(),
    }
}

fn replace_with_text_preserving_cache(part: &mut Value, text: String) {
    let cache = part.get("cache_control").cloned();
    *part = json!({"type": "text", "text": text});
    if let Some(cache) = cache {
        part["cache_control"] = cache;
    }
}

fn is_server_only_anthropic_tool_type(t: &str) -> bool {
    matches!(
        t,
        "web_search" | "computer" | "code_execution" | "bash" | "text_editor"
    ) || t.starts_with("web_search_")
        || t.starts_with("computer_")
        || t.starts_with("code_execution_")
        || t.starts_with("bash_")
        || t.starts_with("text_editor_")
}

fn extract_anthropic_compaction_text(part: &Value) -> Option<String> {
    part.get("content")
        .or_else(|| part.get("summary"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
}

fn strip_anthropic_compaction_blocks(msg: &mut Value) {
    if let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) {
        let before = parts.len();
        parts.retain(|p| kind(p) != "compaction");
        if parts.len() != before && parts.is_empty() {
            parts.push(json!({"type": "text", "text": ""}));
        }
    }
}

fn normalize_anthropic_compaction_blocks(messages: &mut Vec<Value>) -> bool {
    let mut saw_any = false;
    let mut last_valid: Option<(usize, usize)> = None;
    for (i, message) in messages.iter().enumerate() {
        if let Some(parts) = message.get("content").and_then(Value::as_array) {
            for (j, part) in parts.iter().enumerate() {
                if kind(part) == "compaction" {
                    saw_any = true;
                    if extract_anthropic_compaction_text(part).is_some() {
                        last_valid = Some((i, j));
                    }
                }
            }
        }
    }
    if !saw_any {
        return false;
    }

    let Some((last_msg_idx, last_part_idx)) = last_valid else {
        for msg in messages.iter_mut() {
            strip_anthropic_compaction_blocks(msg);
        }
        return true;
    };

    let mut iter = std::mem::take(messages).into_iter().enumerate();
    let mut rebuilt = Vec::new();
    for (i, mut msg) in &mut iter {
        if i < last_msg_idx {
            continue;
        }
        if i == last_msg_idx {
            let mut parts = msg
                .get_mut("content")
                .and_then(Value::as_array_mut)
                .map(std::mem::take)
                .unwrap_or_default();
            let comp_part = &parts[last_part_idx];
            let summary = extract_anthropic_compaction_text(comp_part).unwrap_or_default();
            let cache_control = comp_part.get("cache_control").cloned();
            let mut leading_block = json!({
                "type": "text",
                "text": format!("[Compacted context]\n{summary}")
            });
            if let Some(cache) = cache_control {
                leading_block["cache_control"] = cache;
            }
            rebuilt.push(json!({
                "role": "user",
                "content": [leading_block]
            }));

            let trailing: Vec<Value> = parts
                .drain((last_part_idx + 1)..)
                .filter(|p| kind(p) != "compaction")
                .collect();
            if !trailing.is_empty() {
                msg["content"] = Value::Array(trailing);
                rebuilt.push(msg);
            }
        } else {
            strip_anthropic_compaction_blocks(&mut msg);
            rebuilt.push(msg);
        }
    }
    *messages = rebuilt;
    true
}

fn normalize_messages(body: &mut Value) -> Result<bool, StructuredError> {
    let mut changed = false;
    let mut activated = Vec::new();
    let mut definitions = Vec::new();
    if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
        if normalize_anthropic_compaction_blocks(messages) {
            changed = true;
        }
        for (i, message) in messages.iter_mut().enumerate() {
            if let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) {
                for (j, part) in parts.iter_mut().enumerate() {
                    let fail = |message| invalid(&format!("messages[{i}].content[{j}]"), message);
                    match kind(part) {
                        "thinking" if part.get("signature").is_none_or(Value::is_null) => {
                            part["signature"] = json!("");
                            changed = true;
                        }
                        "document" => {
                            if let Some(decoded) = decode_plaintext_document(part) {
                                replace_with_text_preserving_cache(part, decoded);
                                changed = true;
                            }
                        }
                        "server_tool_use" => {
                            let name = part
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("server_tool");
                            let input = part.get("input").cloned().unwrap_or_else(|| json!({}));
                            replace_with_text_preserving_cache(
                                part,
                                format!("[Server tool use: {name} {input}]"),
                            );
                            changed = true;
                        }
                        "web_search_tool_result" => {
                            let text = format_web_search_tool_result_block(part);
                            replace_with_text_preserving_cache(part, text);
                            changed = true;
                        }
                        "search_result" => {
                            let text = format_search_result_block(part);
                            replace_with_text_preserving_cache(part, text);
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
                            replace_with_text_preserving_cache(
                                part,
                                format!("[Tool available: {name}]"),
                            );
                            changed = true;
                        }
                        "tool_result" => {
                            if let Some(results) =
                                part.get_mut("content").and_then(Value::as_array_mut)
                            {
                                for result in results {
                                    match kind(result) {
                                        "tool_reference" => {
                                            let name = reference_name(result)
                                                .ok_or_else(|| {
                                                    fail("Tool reference requires a name")
                                                })?
                                                .to_owned();
                                            activated.push(name.clone());
                                            replace_with_text_preserving_cache(
                                                result,
                                                format!("[Tool reference: {name}]"),
                                            );
                                            changed = true;
                                        }
                                        "document" => {
                                            if let Some(decoded) = decode_plaintext_document(result)
                                            {
                                                replace_with_text_preserving_cache(result, decoded);
                                                changed = true;
                                            }
                                        }
                                        "search_result" => {
                                            let text = format_search_result_block(result);
                                            replace_with_text_preserving_cache(result, text);
                                            changed = true;
                                        }
                                        _ => {}
                                    }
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
    let has_mcp_servers = body
        .get("mcp_servers")
        .and_then(Value::as_array)
        .is_some_and(|s| !s.is_empty());
    if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
        let before_len = tools.len();
        tools.retain(|t| {
            let t_type = kind(t);
            if t_type == "mcp_toolset" && !has_mcp_servers {
                return false;
            }
            let has_schema = t.get("input_schema").is_some_and(|s| !s.is_null());
            if !has_schema && is_server_only_anthropic_tool_type(t_type) {
                return false;
            }
            true
        });
        if tools.len() != before_len {
            changed = true;
        }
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
    if let Some(stops) = body.get_mut("stop_sequences") {
        if stops.is_null() {
            body.as_object_mut().unwrap().remove("stop_sequences");
            changed = true;
        } else if let Some(arr) = stops.as_array_mut() {
            let before_len = arr.len();
            arr.retain(|v| v.as_str().is_some_and(|s| !s.is_empty()));
            if arr.len() != before_len {
                changed = true;
            }
            if arr.is_empty() {
                body.as_object_mut().unwrap().remove("stop_sequences");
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

fn qualify_chat_namespace(ns: &str, name: &str) -> String {
    if ns.is_empty()
        || name.starts_with(&format!("{ns}."))
        || name.starts_with(&format!("{ns}::"))
        || name.starts_with(&format!("{ns}__"))
    {
        name.to_string()
    } else {
        format!("{ns}.{name}")
    }
}

fn extract_namespace_parts(v: Option<&Value>) -> Option<(String, Option<String>)> {
    let v = v?;
    match v {
        Value::String(s) if !s.trim().is_empty() => Some((s.trim().to_string(), None)),
        Value::Object(o) => {
            let name = o.get("name").and_then(Value::as_str)?.trim();
            if name.is_empty() {
                return None;
            }
            let desc = o
                .get("description")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|d| !d.is_empty())
                .map(str::to_string);
            Some((name.to_string(), desc))
        }
        _ => None,
    }
}

fn normalize_one_chat_tool(
    tool: Value,
    inherited_ns: Option<(&str, Option<&str>)>,
    out: &mut Vec<Value>,
) -> bool {
    let Some(mut obj) = tool.as_object().cloned() else {
        out.push(tool);
        return false;
    };
    let t_type = obj.get("type").and_then(Value::as_str).unwrap_or("").to_string();
    if t_type == "namespace" {
        if let (Some(ns), Some(members)) = (
            obj.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()),
            obj.get("tools").and_then(Value::as_array),
        ) {
            let ns_desc = obj
                .get("description")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            for member in members {
                normalize_one_chat_tool(member.clone(), Some((ns, ns_desc)), out);
            }
            return true;
        }
    }

    let mut mutated = inherited_ns.is_some();
    let explicit_ns = extract_namespace_parts(
        obj.get("namespace")
            .or_else(|| obj.get("function").and_then(|f| f.get("namespace"))),
    );
    if obj.remove("namespace").is_some() {
        mutated = true;
    }

    // Normalize cross-protocol flat Responses or Anthropic `input_schema` tool into OpenAI `function`.
    if !obj.get("function").is_some_and(Value::is_object) {
        if let Some(name) = obj.get("name").and_then(Value::as_str).map(str::to_string) {
            let mut fn_obj = serde_json::Map::new();
            fn_obj.insert("name".into(), Value::String(name));
            if let Some(desc) = obj.get("description").filter(|v| !v.is_null()) {
                fn_obj.insert("description".into(), desc.clone());
            }
            let params = if t_type == "custom" {
                json!({
                    "type": "object",
                    "properties": {"input": {"type": "string", "description": "The raw payload to pass to this custom tool."}},
                    "required": ["input"],
                    "additionalProperties": false
                })
            } else {
                obj.get("parameters")
                    .or_else(|| obj.get("input_schema"))
                    .filter(|v| !v.is_null())
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "object"}))
            };
            fn_obj.insert("parameters".into(), params);
            if let Some(strict) = obj.get("strict").filter(|v| !v.is_null()) {
                fn_obj.insert("strict".into(), strict.clone());
            }
            let mut next = serde_json::Map::new();
            next.insert("type".into(), Value::String("function".into()));
            next.insert("function".into(), Value::Object(fn_obj));
            obj = next;
            mutated = true;
        }
    }

    if let Some(fn_obj) = obj.get_mut("function").and_then(Value::as_object_mut) {
        if fn_obj.remove("namespace").is_some() {
            mutated = true;
        }
        let ns_pair = explicit_ns
            .as_ref()
            .map(|(n, d)| (n.as_str(), d.as_deref()))
            .or(inherited_ns);
        if let Some((ns, ns_desc)) = ns_pair {
            if let Some(name) = fn_obj.get("name").and_then(Value::as_str).map(str::to_string) {
                let q = qualify_chat_namespace(ns, &name);
                if q != name {
                    fn_obj.insert("name".into(), Value::String(q));
                    mutated = true;
                }
            }
            if let Some(nd) = ns_desc {
                let existing = fn_obj
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let combined = if existing.is_empty() {
                    nd.to_string()
                } else {
                    format!("{nd}\n{existing}")
                };
                fn_obj.insert("description".into(), Value::String(combined));
                mutated = true;
            }
        }
    }

    out.push(Value::Object(obj));
    mutated
}

fn escape_regex_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        if matches!(
            ch,
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn normalize_vllm_structured_outputs(body: &mut Value) -> bool {
    let mut changed = false;
    let so = body.get("structured_outputs").cloned();

    let guided_json = body
        .get("guided_json")
        .filter(|v| !v.is_null())
        .cloned()
        .or_else(|| {
            so.as_ref().and_then(|o| {
                o.get("json")
                    .or_else(|| o.get("json_schema"))
                    .filter(|v| !v.is_null())
                    .cloned()
            })
        });
    let guided_regex = body
        .get("guided_regex")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            so.as_ref()
                .and_then(|o| o.get("regex"))
                .and_then(Value::as_str)
                .map(str::to_string)
        });
    let guided_choice = body
        .get("guided_choice")
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| {
            so.as_ref()
                .and_then(|o| o.get("choice"))
                .and_then(Value::as_array)
                .cloned()
        });
    let guided_grammar = body
        .get("guided_grammar")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            so.as_ref()
                .and_then(|o| o.get("grammar"))
                .and_then(Value::as_str)
                .map(str::to_string)
        });

    let has_rf = body.get("response_format").is_some_and(|v| !v.is_null());
    let has_rx = body.get("regex").is_some_and(|v| !v.is_null());
    let has_ebnf = body.get("ebnf").is_some_and(|v| !v.is_null());

    if !has_rf && !has_rx && !has_ebnf {
        if let Some(gj) = guided_json {
            let schema = match gj {
                Value::String(s) => serde_json::from_str::<Value>(&s).ok(),
                Value::Object(_) => Some(gj),
                _ => None,
            };
            if let Some(schema_obj) = schema.filter(Value::is_object) {
                body["response_format"] = json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": "guided_json",
                        "schema": schema_obj,
                    }
                });
                changed = true;
            }
        } else if let Some(rx) = guided_regex.filter(|s| !s.is_empty()) {
            body["regex"] = Value::String(rx);
            changed = true;
        } else if let Some(choices) = guided_choice {
            let literals: Vec<String> = choices
                .iter()
                .filter_map(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(escape_regex_literal)
                .collect();
            if !literals.is_empty() {
                body["regex"] = Value::String(format!("^({})$", literals.join("|")));
                changed = true;
            }
        } else if let Some(gram) = guided_grammar.filter(|s| !s.is_empty()) {
            body["ebnf"] = Value::String(gram);
            changed = true;
        }
    }

    if let Some(obj) = body.as_object_mut() {
        for key in [
            "structured_outputs",
            "guided_json",
            "guided_regex",
            "guided_choice",
            "guided_grammar",
        ] {
            if obj.remove(key).is_some() {
                changed = true;
            }
        }
    }
    changed
}

fn normalize_chat(body: &mut Value) -> Result<bool, StructuredError> {
    let mut changed = false;

    // 1. Coerce `messages[].content` and `messages[].tool_calls[]`.
    if let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) {
        for msg in msgs {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
            if matches!(role, "user" | "system" | "developer" | "tool")
                && msg.get("content").is_some_and(Value::is_null)
            {
                msg["content"] = Value::String(String::new());
                changed = true;
            }
            if let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) {
                for part in parts {
                    if matches!(kind(part), "input_text" | "output_text") {
                        part["type"] = Value::String("text".into());
                        changed = true;
                    }
                }
            }
            if let Some(tcs) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for tc in tcs {
                    let Some(tc_obj) = tc.as_object_mut() else { continue };
                    let outer_ns = extract_namespace_parts(tc_obj.get("namespace"));
                    if tc_obj.remove("namespace").is_some() {
                        changed = true;
                    }
                    if let Some(fn_obj) = tc_obj.get_mut("function").and_then(Value::as_object_mut) {
                        let inner_ns = extract_namespace_parts(fn_obj.get("namespace"));
                        if fn_obj.remove("namespace").is_some() {
                            changed = true;
                        }
                        if let Some((ns, _)) = outer_ns.or(inner_ns) {
                            if let Some(name) =
                                fn_obj.get("name").and_then(Value::as_str).map(str::to_string)
                            {
                                let q = qualify_chat_namespace(&ns, &name);
                                if q != name {
                                    fn_obj.insert("name".into(), Value::String(q));
                                    changed = true;
                                }
                            }
                        }
                        if normalize_tool_call_arguments_field(fn_obj) {
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    // 2. Normalize cross-protocol `tools` (Responses flat / Anthropic `input_schema` / `namespace`).
    if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
        let mut normalized_tools = Vec::with_capacity(tools.len());
        let mut tools_mutated = false;
        for t in std::mem::take(tools) {
            if normalize_one_chat_tool(t, None, &mut normalized_tools) {
                tools_mutated = true;
            }
        }
        *tools = normalized_tools;
        if tools_mutated {
            changed = true;
        }
    }

    // 3. Filter `""` out of `stop` (remove `stop` if empty array / empty string / null).
    if let Some(stop_val) = body.get_mut("stop") {
        match stop_val {
            Value::Null => {
                body.as_object_mut().unwrap().remove("stop");
                changed = true;
            }
            Value::String(s) if s.is_empty() => {
                body.as_object_mut().unwrap().remove("stop");
                changed = true;
            }
            Value::Array(arr) => {
                let before_len = arr.len();
                arr.retain(|v| v.as_str().is_some_and(|s| !s.is_empty()));
                if arr.len() != before_len {
                    changed = true;
                }
                if arr.is_empty() {
                    body.as_object_mut().unwrap().remove("stop");
                    changed = true;
                }
            }
            _ => {}
        }
    }

    // 4. Copy top-level `enable_thinking` bool into `chat_template_kwargs.enable_thinking` if absent.
    if let Some(et) = body.get("enable_thinking").and_then(Value::as_bool) {
        let kwargs = body
            .as_object_mut()
            .unwrap()
            .entry("chat_template_kwargs")
            .or_insert_with(|| json!({}));
        if kwargs.is_null() {
            *kwargs = json!({});
            changed = true;
        }
        if let Some(kobj) = kwargs.as_object_mut() {
            if kobj.get("enable_thinking").is_none_or(Value::is_null) {
                kobj.insert("enable_thinking".into(), Value::Bool(et));
                changed = true;
            }
        }
    }

    // 5. Map vLLM `structured_outputs` / `guided_*` into `response_format` / `regex` / `ebnf`.
    if normalize_vllm_structured_outputs(body) {
        changed = true;
    }

    // 6. Drop `stream_options` when `stream` is false/omitted so SMG doesn't reject template payloads.
    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if !is_stream && body.get("stream_options").is_some() {
        body.as_object_mut().unwrap().remove("stream_options");
        changed = true;
    }

    // 7. Auto-enable `logprobs: true` when `top_logprobs` is supplied.
    if body.get("top_logprobs").is_some_and(|v| !v.is_null())
        && !body.get("logprobs").and_then(Value::as_bool).unwrap_or(false)
    {
        body["logprobs"] = json!(true);
        changed = true;
    }

    // 8. Clamp `min_tokens` if it exceeds `max_completion_tokens` / `max_tokens`.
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

    // 9. Normalize cross-protocol `tool_choice` and missing-tools / missing-function edge cases.
    if let Some(tc) = body.get("tool_choice").cloned() {
        let translated = match &tc {
            Value::Object(map) => {
                let ns = extract_namespace_parts(
                    map.get("namespace")
                        .or_else(|| map.get("function").and_then(|f| f.get("namespace"))),
                );
                let qualify = |raw: &str| match &ns {
                    Some((n, _)) => qualify_chat_namespace(n, raw),
                    None => raw.to_string(),
                };
                match map.get("type").and_then(Value::as_str) {
                    Some("auto") => Some(json!("auto")),
                    Some("any" | "required") => Some(json!("required")),
                    Some("none") => Some(json!("none")),
                    Some("tool") => map
                        .get("name")
                        .and_then(Value::as_str)
                        .map(|n| json!({"type": "function", "function": {"name": qualify(n)}})),
                    Some("function") if !map.contains_key("function") => map
                        .get("name")
                        .and_then(Value::as_str)
                        .map(|n| json!({"type": "function", "function": {"name": qualify(n)}})),
                    Some("function") if ns.is_some() => tc
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .map(|n| json!({"type": "function", "function": {"name": qualify(n)}})),
                    _ => None,
                }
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

    #[test]
    fn normalizes_chat_arguments_content_tools_stop_thinking_and_guided_outputs() {
        let mut chat = json!({
            "messages": [
                {"role": "system", "content": null},
                {"role": "user", "content": [
                    {"type": "input_text", "text": "hello"},
                    {"type": "output_text", "text": "world"}
                ]},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "namespace": "ws", "function": {"name": "read", "arguments": {"path": "a.rs"}}},
                    {"id": "c2", "type": "function", "function": {"name": "ping", "arguments": "   "}},
                    {"id": "c3", "type": "function", "function": {"name": "noop", "arguments": null}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": null}
            ],
            "tools": [
                {"type": "function", "name": "flat_fn", "parameters": {"type": "object"}},
                {"name": "anth_fn", "description": "from claude", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}},
                {"type": "namespace", "name": "mcp", "description": "MCP tools", "tools": [
                    {"type": "function", "name": "search", "description": "web", "parameters": {"type": "object"}}
                ]}
            ],
            "tool_choice": {"type": "function", "namespace": "mcp", "name": "search"},
            "stop": ["", "STOP_HERE", ""],
            "enable_thinking": false,
            "structured_outputs": {"choice": ["yes", "no+maybe"]}
        });
        assert!(normalize(CHAT_PATH, &mut chat).unwrap());
        assert_eq!(chat["messages"][0]["content"], "");
        assert_eq!(chat["messages"][1]["content"][0]["type"], "text");
        assert_eq!(chat["messages"][1]["content"][1]["type"], "text");
        assert_eq!(chat["messages"][2]["tool_calls"][0]["function"]["name"], "ws.read");
        assert_eq!(chat["messages"][2]["tool_calls"][0]["function"]["arguments"], r#"{"path":"a.rs"}"#);
        assert_eq!(chat["messages"][2]["tool_calls"][1]["function"]["arguments"], "{}");
        assert_eq!(chat["messages"][2]["tool_calls"][2]["function"]["arguments"], "{}");
        assert_eq!(chat["messages"][3]["content"], "");
        assert_eq!(chat["tools"][0]["function"]["name"], "flat_fn");
        assert_eq!(chat["tools"][1]["function"]["name"], "anth_fn");
        assert_eq!(chat["tools"][1]["function"]["parameters"]["properties"]["q"]["type"], "string");
        assert_eq!(chat["tools"][2]["function"]["name"], "mcp.search");
        assert_eq!(chat["tool_choice"], json!({"type": "function", "function": {"name": "mcp.search"}}));
        assert_eq!(chat["stop"], json!(["STOP_HERE"]));
        assert_eq!(chat["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(chat["regex"], "^(yes|no\\+maybe)$");
        assert!(chat.get("structured_outputs").is_none());

        let mut empty_stop = json!({"messages": [{"role": "user", "content": "x"}], "stop": [""]});
        assert!(normalize(CHAT_PATH, &mut empty_stop).unwrap());
        assert!(empty_stop.get("stop").is_none());
    }

    #[test]
    fn normalizes_messages_server_tools_documents_and_search_history() {
        use base64::Engine as _;
        let b64 = base64::engine::general_purpose::STANDARD.encode("hello plain");
        let mut msg = json!({
            "tools": [
                {"type": "web_search_20250305", "name": "web_search"},
                {"type": "bash_20250124", "name": "bash"},
                {"type": "mcp_toolset", "mcp_server_name": "srv"},
                {"name": "read_file", "input_schema": {"type": "object"}}
            ],
            "messages": [
                {"role": "user", "content": [
                    {"type": "document", "title": "readme.txt", "source": {"type": "text", "data": "doc body"}},
                    {"type": "document", "title": "notes.txt", "source": {"type": "base64", "media_type": "text/plain; charset=utf-8", "data": b64}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "rust"}},
                    {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
                        {"type": "web_search_result", "title": "Rust Lang", "url": "https://rust-lang.org", "encrypted_content": ""}
                    ]},
                    {"type": "search_result", "title": "Crate", "source": "https://crates.io", "content": [{"type": "text", "text": "snippet"}]}
                ]}
            ]
        });
        assert!(normalize(MESSAGES_PATH, &mut msg).unwrap());
        assert_eq!(msg["tools"].as_array().unwrap().len(), 1);
        assert_eq!(msg["tools"][0]["name"], "read_file");
        assert_eq!(msg["messages"][0]["content"][0], json!({"type": "text", "text": "[readme.txt]\ndoc body"}));
        assert_eq!(msg["messages"][0]["content"][1], json!({"type": "text", "text": "[notes.txt]\nhello plain"}));
        assert_eq!(msg["messages"][1]["content"][0]["type"], "text");
        assert!(msg["messages"][1]["content"][1]["text"].as_str().unwrap().contains("https://rust-lang.org"));
        assert!(msg["messages"][1]["content"][2]["text"].as_str().unwrap().contains("snippet"));
    }

    #[test]
    fn normalizes_responses_dict_tool_output_and_builtin_shell_patch_tools() {
        let mut body = json!({
            "tools": [
                {"type": "local_shell"},
                {"type": "apply_patch"}
            ],
            "tool_choice": {"type": "apply_patch"},
            "input": [
                {"type": "function_call_output", "call_id": "c1", "output": {"ok": true, "lines": 3}},
                {"type": "custom_tool_call_output", "call_id": "c2", "output": {"status": "done"}}
            ]
        });
        assert!(normalize(RESPONSES_PATH, &mut body).unwrap());
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["name"], "shell");
        assert_eq!(body["tools"][1]["type"], "function");
        assert_eq!(body["tools"][1]["name"], "apply_patch");
        assert_eq!(body["tool_choice"], json!({"type": "function", "name": "apply_patch"}));
        assert_eq!(body["input"][0]["output"], r#"{"ok":true,"lines":3}"#);
        assert_eq!(body["input"][1]["output"], r#"{"status":"done"}"#);
    }

    #[test]
    fn sanitizes_malformed_and_non_object_historical_tool_arguments() {
        let broken_args =
            r#"{"cmd": "node /Users/luochuhan/.codex/skills/anysearch/scripts/anysearch_cli.js", "yield_time_ms": "#;
        let valid_args = r#"{"cmd":  "ls -la"}"#;

        let mut resp = json!({
            "input": [
                {"type": "function_call", "call_id": "c_broken", "name": "exec_command", "arguments": broken_args},
                {"type": "function_call", "call_id": "c_array", "name": "exec_command", "arguments": "[1, 2]"},
                {"type": "function_call", "call_id": "c_blank", "name": "exec_command", "arguments": "  "},
                {"type": "function_call", "call_id": "c_valid", "name": "exec_command", "arguments": valid_args}
            ]
        });
        assert!(normalize(RESPONSES_PATH, &mut resp).unwrap());
        let wrapped_broken: Value =
            serde_json::from_str(resp["input"][0]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(wrapped_broken["_raw_arguments"], broken_args);
        let wrapped_array: Value =
            serde_json::from_str(resp["input"][1]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(wrapped_array["_raw_arguments"], "[1, 2]");
        assert_eq!(resp["input"][2]["arguments"], "{}");
        // Valid JSON object strings must stay byte-for-byte identical.
        assert_eq!(resp["input"][3]["arguments"], valid_args);

        let mut chat = json!({
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "tc_broken", "type": "function", "function": {"name": "exec_command", "arguments": broken_args}},
                    {"id": "tc_valid", "type": "function", "function": {"name": "exec_command", "arguments": valid_args}}
                ]}
            ]
        });
        assert!(normalize(CHAT_PATH, &mut chat).unwrap());
        let chat_wrapped: Value = serde_json::from_str(
            chat["messages"][0]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(chat_wrapped["_raw_arguments"], broken_args);
        assert_eq!(
            chat["messages"][0]["tool_calls"][1]["function"]["arguments"],
            valid_args
        );
    }

    #[test]
    fn decodes_miv_compaction_encrypted_content_and_degrades_foreign_blob() {
        use base64::Engine as _;
        let encoded = format!(
            "{MIV_COMPACTION_BLOB_PREFIX}{}",
            base64::engine::general_purpose::STANDARD.encode("Step 1: edited config.rs")
        );
        let mut body = json!({
            "input": [
                {"type": "compaction", "id": "cmp_local", "encrypted_content": encoded},
                {"type": "compaction", "id": "cmp_cloud", "encrypted_content": "gAAAAABforeignCloudFernetPayload"},
                {"type": "compaction", "id": "cmp_empty"}
            ]
        });
        assert!(normalize(RESPONSES_PATH, &mut body).unwrap());
        let items = body["input"].as_array().unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["type"], "message");
        assert_eq!(items[0]["role"], "user");
        assert_eq!(
            items[0]["content"],
            "[Compacted context]\nStep 1: edited config.rs"
        );
        assert_eq!(items[1]["type"], "message");
        assert_eq!(items[1]["role"], "user");
        assert!(items[1]["content"]
            .as_str()
            .unwrap()
            .contains("external provider"));
    }

    #[test]
    fn normalizes_anthropic_compaction_truncating_prior_history() {
        let mut body = json!({
            "messages": [
                {"role": "user", "content": "OLD_TURN_SECRET"},
                {"role": "assistant", "content": [{"type": "text", "text": "OLD_REPLY"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "DISCARDED_BEFORE_COMPACTION"},
                        {
                            "type": "compaction",
                            "content": "Concise summary of prior work",
                            "cache_control": {"type": "ephemeral"}
                        },
                        {"type": "text", "text": "Continuing from summary"}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "compaction", "content": null},
                        {"type": "text", "text": "Next user turn"}
                    ]
                }
            ]
        });
        assert!(normalize(MESSAGES_PATH, &mut body).unwrap());
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(
            msgs[0]["content"][0]["text"],
            "[Compacted context]\nConcise summary of prior work"
        );
        assert_eq!(msgs[0]["content"][0]["cache_control"], json!({"type": "ephemeral"}));
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["content"].as_array().unwrap().len(), 1);
        assert_eq!(msgs[1]["content"][0]["text"], "Continuing from summary");
        assert_eq!(msgs[2]["role"], "user");
        assert_eq!(msgs[2]["content"].as_array().unwrap().len(), 1);
        assert_eq!(msgs[2]["content"][0]["text"], "Next user turn");

        let mut null_only = json!({
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "compaction", "content": null}]
                },
                {"role": "user", "content": "hi"}
            ]
        });
        assert!(normalize(MESSAGES_PATH, &mut null_only).unwrap());
        assert_eq!(null_only["messages"][0]["content"], json!([{"type": "text", "text": ""}]));
    }
}
