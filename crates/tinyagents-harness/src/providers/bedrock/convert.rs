//! TinyInference messages keep host-only records and provider reasoning
//! separate from text. Never replay those into an AWS system message.
use serde_json::{Value, json};
use std::collections::HashMap;
use tinyinference_llm::message::{SystemMessage, replay_system_state};
use tinyinference_llm::model::ToolChoice;
use tinyinference_llm::{
    ContentBlock, Error, Message, MessageDelta, ModelRequest, ModelResponse, ModelStreamItem,
    Result, ToolCall, ToolDelta, Usage,
};

fn content(parts: &[ContentBlock]) -> Result<Value> {
    let mut out = Vec::new();
    for part in parts {
        match part {
            ContentBlock::Text(t) => out.push(json!({"type":"text","text":t})),
            ContentBlock::Json(data) => out.push(json!({"type":"text","text":data.to_string()})),
            ContentBlock::Image(image) if image.url.starts_with("data:image/") => {
                out.push(json!({"type":"image_url","image_url":{"url":image.url}}))
            }
            ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::ProviderExtension(_) => continue,
            _ => {
                return Err(Error::Unsupported(
                    "Use text or inline base64 images with Bedrock.".into(),
                ));
            }
        }
    }
    if out.len() == 1 && out[0]["text"].is_string() {
        return Ok(out[0]["text"].take());
    }
    Ok(Value::Array(out))
}

fn visible_text(parts: &[ContentBlock]) -> String {
    let mut text = String::new();
    for part in parts {
        match part {
            ContentBlock::Text(s) => text.push_str(s),
            ContentBlock::Json(value) => text.push_str(&value.to_string()),
            _ => {}
        }
    }
    text
}

pub(super) fn payload(input: &ModelRequest, default: &str, stream: bool) -> Result<Value> {
    let mut messages = Vec::new();
    let mut systems = Vec::new();
    for message in &input.messages {
        let item = match message {
            Message::System(m) => {
                // Replay only the prompt. The caller already selected the active tools.
                systems.push(Message::System(SystemMessage {
                    sections: m.sections.clone(),
                    ..SystemMessage::text(visible_text(&m.content))
                }));
                continue;
            }
            Message::User(m) => json!({"role":"user","content":content(&m.content)?}),
            Message::Tool(t) => {
                json!({"role":"tool","tool_call_id":t.tool_call_id,"content":content(&t.content)?})
            }
            Message::Assistant(a) => {
                let mut turn = json!({"role":"assistant","content":visible_text(&a.content)});
                for block in &a.content {
                    if let ContentBlock::ProviderExtension(value) = block
                        && let Some(state) = value.get("bedrock_replay")
                    {
                        turn["bedrock_replay"] = state.clone();
                    }
                }
                if !a.tool_calls.is_empty() {
                    turn["tool_calls"]=Value::Array(a.tool_calls.iter().map(|tc|json!({
                        "type":"function","id":tc.id,"function":{"name":tc.name,"arguments":tc.arguments.to_string()}
                    })).collect());
                }
                turn
            }
            Message::Custom(_) => continue,
        };
        messages.push(item);
    }
    let (system, _) = replay_system_state(&systems);
    if !system.is_empty() {
        messages.insert(0, json!({"role":"system","content":system}));
    }
    let mut out = json!({"model":input.model.as_deref().unwrap_or(default),"messages":messages,"stream":stream});
    if !input.tools.is_empty() && input.tool_choice != ToolChoice::None {
        out["tools"]=Value::Array(input.tools.iter().map(|t|json!({
            "type":"function","function":{"name":t.name,"description":t.description,"parameters":t.parameters}
        })).collect());
        match &input.tool_choice {
            ToolChoice::Required => out["tool_choice"] = json!("required"),
            ToolChoice::Tool(name) => {
                out["tool_choice"] = json!({"type":"function","function":{"name":name}})
            }
            _ => {}
        }
    }
    if let Some(n) = input.max_tokens {
        out["max_tokens"] = json!(n);
    }
    Ok(out)
}

fn usage(data: &Value) -> Usage {
    let count = |paths: &[&str]| {
        paths
            .iter()
            .find_map(|path| data.pointer(path)?.as_u64())
            .unwrap_or_default()
    };
    let cache_read_tokens = count(&[
        "/prompt_tokens_details/cached_tokens",
        "/input_tokens_details/cached_tokens",
        "/cache_read_input_tokens",
        "/cacheReadInputTokens",
    ]);
    let cache_creation_tokens = count(&[
        "/prompt_tokens_details/cache_write_tokens",
        "/input_tokens_details/cache_write_tokens",
        "/cache_creation_input_tokens",
        "/cacheWriteInputTokens",
    ]);
    // Native Converse and Claude counts exclude cache reads and writes.
    // Chat and Responses already include their nested cache details.
    let mut input_tokens = count(&["/prompt_tokens", "/input_tokens", "/inputTokens"]);
    if data.get("inputTokens").is_some()
        || data.get("cache_read_input_tokens").is_some()
        || data.get("cache_creation_input_tokens").is_some()
    {
        input_tokens = input_tokens
            .saturating_add(cache_read_tokens)
            .saturating_add(cache_creation_tokens);
    }
    let output_tokens = count(&["/completion_tokens", "/output_tokens", "/outputTokens"]);
    Usage {
        input_tokens,
        output_tokens,
        total_tokens: input_tokens.saturating_add(output_tokens),
        cache_read_tokens,
        cache_creation_tokens,
        reasoning_tokens: count(&[
            "/completion_tokens_details/reasoning_tokens",
            "/output_tokens_details/reasoning_tokens",
            "/reasoning_tokens",
            "/reasoningTokens",
        ]),
        ..Default::default()
    }
}

pub(super) fn complete(data: &Value) -> Result<ModelResponse> {
    let choice = data
        .pointer("/choices/0")
        .ok_or_else(|| Error::Model("Empty Bedrock response".into()))?;
    let message = &choice["message"];
    let mut out = ModelResponse::assistant(message["content"].as_str().unwrap_or_default());
    if let Some(state) = message.get("bedrock_replay") {
        out.message.content.push(ContentBlock::ProviderExtension(
            json!({"bedrock_replay":state}),
        ));
    }
    for call in message["tool_calls"].as_array().into_iter().flatten() {
        let id = call["id"].as_str().unwrap_or_default();
        let name = call["function"]["name"].as_str().unwrap_or_default();
        let args = call["function"]["arguments"].as_str().unwrap_or("{}");
        out.message
            .tool_calls
            .push(match serde_json::from_str(args) {
                Ok(value) => ToolCall::new(id, name, value),
                Err(error) => ToolCall::invalid(id, name, args, error.to_string()),
            });
    }
    if let Some(u) = data.get("usage").filter(|u| u.is_object()) {
        out = out.with_usage(usage(u));
    }
    Ok(out.with_finish_reason(choice["finish_reason"].as_str().unwrap_or("stop")))
}

pub(super) fn fragments(
    event: &Value,
    calls: &mut HashMap<usize, String>,
) -> Result<Vec<ModelStreamItem>> {
    let delta = &event["choices"][0]["delta"];
    let mut out = Vec::new();
    if let Some(text) = delta["content"].as_str().filter(|s| !s.is_empty()) {
        out.push(ModelStreamItem::MessageDelta(MessageDelta::text(text)));
    }
    for t in delta["tool_calls"].as_array().into_iter().flatten() {
        let i = t["index"].as_u64().unwrap_or_default() as usize;
        if let Some(id) = t["id"].as_str() {
            calls.insert(i, id.into());
        }
        let id = calls
            .get(&i)
            .ok_or_else(|| Error::Model("Missing streamed tool call id".into()))?;
        out.push(ModelStreamItem::ToolCallDelta(ToolDelta {
            call_id: id.clone(),
            content_index: Some(i),
            tool_name: t["function"]["name"].as_str().map(String::from),
            content: t["function"]["arguments"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
        }));
    }
    if let Some(u) = event.get("usage").filter(|u| u.is_object()) {
        out.push(ModelStreamItem::UsageDelta(usage(u)));
    }
    Ok(out)
}
