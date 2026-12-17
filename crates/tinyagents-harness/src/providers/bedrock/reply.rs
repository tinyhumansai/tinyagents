//! Present AWS event frames and SSE as the app's Chat Completions stream.
//! Errors and truncated replies stop the turn before a tool can run.
use super::types::{Answer, Api, Request, Stream, ToolBlock};
use aws_smithy_eventstream::frame::{DecodedFrame, MessageFrameDecoder};
use base64::{Engine, engine::general_purpose::STANDARD};
use bytes::BytesMut;
use serde_json::{Value, json};
use std::collections::HashMap;

const MAX_SSE_LINE: usize = 1024 * 1024;

fn finish(reason: &str, tools: bool) -> Result<&'static str, String> {
    Ok(match reason {
        "malformed_model_output" | "malformed_tool_use" => {
            return Err(format!("Bedrock rejected the output: {reason}"));
        }
        "max_tokens" | "max_output_tokens" | "length" | "model_context_window_exceeded" => "length",
        "content_filtered" | "content_filter" | "guardrail_intervened" | "refusal" => {
            "content_filter"
        }
        _ if tools => "tool_calls",
        _ => "stop",
    })
}

fn tool(id: &Value, name: &Value, args: String) -> Value {
    json!({"id":id,"type":"function","function":{"name":name,"arguments":args}})
}

fn error(v: &Value) -> String {
    v.pointer("/error/message")
        .or_else(|| v.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("Bedrock did not complete the request.")
        .chars()
        .take(400)
        .collect()
}

fn responses_stop(v: &Value) -> Result<&str, String> {
    match v["status"].as_str() {
        Some("completed") => Ok("stop"),
        Some("incomplete") => Ok(v
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
            .unwrap_or("length")),
        _ => Err(error(v)),
    }
}

impl Answer {
    fn new(model: &str) -> Self {
        Self {
            prefix: (model.starts_with("openai.gpt-oss-") && model.contains(':')).then(String::new),
        }
    }

    fn push(&mut self, piece: &str) -> String {
        let Some(buffer) = self.prefix.as_mut() else {
            return piece.to_string();
        };
        buffer.push_str(piece);
        let start = buffer.trim_start();
        if "<reasoning>".starts_with(start) {
            return String::new();
        }
        let text = if start.starts_with("<reasoning>") {
            let Some((_, answer)) = start.split_once("</reasoning>") else {
                return String::new();
            };
            answer.trim_start().to_owned()
        } else {
            std::mem::take(buffer)
        };
        self.prefix = None;
        text
    }

    fn end(&mut self) -> String {
        self.prefix
            .take()
            .filter(|text| !text.trim_start().starts_with("<reasoning>"))
            .unwrap_or_default()
    }
}

pub(super) fn completion(req: &Request, raw: &[u8]) -> Result<Value, String> {
    let mut v: Value = serde_json::from_slice(raw).map_err(|e| e.to_string())?;
    if !v["error"].is_null() {
        return Err(error(&v));
    }
    if req.api == Api::Chat {
        if let Some(Value::String(content)) = v.pointer_mut("/choices/0/message/content") {
            let mut answer = Answer::new(&req.model);
            *content = answer.push(content);
            content.push_str(&answer.end());
        }
        return Ok(v);
    }
    let (parts, stop) = if req.api == Api::Responses {
        (&v["output"], responses_stop(&v)?)
    } else if let Some(parts) = v.pointer("/output/message/content") {
        (
            parts,
            v["stopReason"]
                .as_str()
                .ok_or("Missing Converse stop reason.")?,
        )
    } else {
        (
            &v["content"],
            v["stop_reason"]
                .as_str()
                .ok_or("Missing Messages stop reason.")?,
        )
    };
    let mut text = String::new();
    let mut calls = Vec::new();
    for part in parts.as_array().ok_or("Missing Bedrock output.")? {
        if let Some(t) = part["text"].as_str() {
            text.push_str(t);
        } else if let Some(call) = part.get("toolUse") {
            calls.push(tool(
                &call["toolUseId"],
                &call["name"],
                call["input"].to_string(),
            ));
        } else if part["type"] == "tool_use" {
            calls.push(tool(&part["id"], &part["name"], part["input"].to_string()));
        } else if part["type"] == "function_call" {
            calls.push(tool(
                &part["call_id"],
                &part["name"],
                part["arguments"].as_str().unwrap_or("{}").into(),
            ));
        } else if part["type"] == "message" {
            for block in part["content"].as_array().into_iter().flatten() {
                if let Some(t) = block["text"].as_str().or_else(|| block["refusal"].as_str()) {
                    text.push_str(t);
                }
            }
        }
    }
    let reason = finish(stop, !calls.is_empty())?;
    let mut message = json!({"role":"assistant","content":text});
    if !calls.is_empty() {
        message["tool_calls"] = json!(calls);
    }
    Ok(json!({
        "id":v["id"].as_str().unwrap_or("bedrock"),"object":"chat.completion","model":req.model,"created":0,
        "choices":[{"index":0,"message":message,"finish_reason":reason}],"usage":v["usage"]
    }))
}

impl Stream {
    pub(super) fn new(req: &Request) -> Self {
        Self {
            api: req.api,
            model: req.model.clone(),
            pending: BytesMut::new(),
            frames: MessageFrameDecoder::new(),
            answer: Answer::new(&req.model),
            tools: HashMap::new(),
            has_tools: false,
            counts: json!({}),
            reason: None,
            ended: false,
            metadata_received: false,
        }
    }

    pub fn feed(&mut self, bytes: &[u8]) -> Result<Vec<Value>, String> {
        let mut out = Vec::new();
        if matches!(self.api, Api::Invoke | Api::Converse) {
            self.pending.extend_from_slice(bytes);
            while let DecodedFrame::Complete(frame) = self
                .frames
                .decode_frame(&mut self.pending)
                .map_err(|e| e.to_string())?
            {
                let field = |name: &str| {
                    frame
                        .headers()
                        .iter()
                        .find(|h| h.name().as_str() == name)
                        .and_then(|h| h.value().as_string().ok())
                        .map(|s| s.as_str())
                        .unwrap_or_default()
                };
                let kind = field(":event-type");
                let mut event: Value =
                    serde_json::from_slice(frame.payload()).map_err(|e| e.to_string())?;
                if field(":message-type") != "event" {
                    return Err(error(&event));
                }
                if self.api == Api::Invoke {
                    let payload = STANDARD
                        .decode(
                            event["bytes"]
                                .as_str()
                                .ok_or("Missing InvokeModel payload.")?,
                        )
                        .map_err(|e| e.to_string())?;
                    event = serde_json::from_slice(&payload).map_err(|e| e.to_string())?;
                    if let Some((kind, inner)) = event.as_object().and_then(|o| {
                        o.iter().find(|(k, _)| {
                            k.starts_with("contentBlock")
                                || matches!(k.as_str(), "messageStop" | "metadata")
                        })
                    }) {
                        self.event(kind, inner, &mut out)?;
                    } else {
                        self.event("", &event, &mut out)?;
                    }
                } else {
                    self.event(kind, &event, &mut out)?;
                }
            }
        } else {
            for piece in bytes.split_inclusive(|&b| b == b'\n') {
                let complete = piece.ends_with(b"\n");
                let part = piece.strip_suffix(b"\n").unwrap_or(piece);
                if part.len() > MAX_SSE_LINE - self.pending.len() {
                    return Err("Bedrock SSE line exceeds 1 MiB.".into());
                }
                self.pending.extend_from_slice(part);
                if !complete {
                    continue;
                }
                let line = self.pending.split();
                let line = std::str::from_utf8(&line)
                    .map_err(|e| e.to_string())?
                    .trim();
                let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                    continue;
                };
                if data == "[DONE]" {
                    self.ended = true;
                } else if !data.is_empty() {
                    let event = serde_json::from_str(data).map_err(|e| e.to_string())?;
                    self.event("", &event, &mut out)?;
                }
            }
        }
        Ok(out)
    }

    fn emit(&self, delta: Value, reason: Option<&str>, out: &mut Vec<Value>) {
        let mut chunk = json!({"id":"bedrock","object":"chat.completion.chunk","created":0,"model":self.model,
            "choices":[{"index":0,"delta":delta,"finish_reason":reason}]});
        if reason.is_some() && self.counts.as_object().is_some_and(|o| !o.is_empty()) {
            chunk["usage"] = self.counts.clone();
        }
        out.push(chunk);
    }

    fn event(&mut self, kind: &str, e: &Value, out: &mut Vec<Value>) -> Result<(), String> {
        let kind = e["type"].as_str().unwrap_or(kind);
        if !e["error"].is_null() || kind == "error" || kind == "response.failed" {
            return Err(error(e));
        }
        for u in [&e["usage"], &e["message"]["usage"], &e["response"]["usage"]] {
            if let (Some(dst), Some(src)) = (self.counts.as_object_mut(), u.as_object()) {
                dst.extend(src.clone());
            }
        }
        if self.api == Api::Chat {
            let Some(choice) = e.pointer("/choices/0") else {
                return Ok(());
            };
            let mut delta = choice["delta"].clone();
            if let Some(t) = delta["content"].as_str() {
                delta["content"] = json!(self.answer.push(t));
            }
            self.has_tools |= delta["tool_calls"].is_array();
            if let Some(reason) = choice["finish_reason"].as_str() {
                self.reason = Some(reason.into());
                self.ended = true;
            }
            if !delta.is_null() {
                self.emit(delta, None, out);
            }
            return Ok(());
        }

        let index = ["index", "contentBlockIndex", "output_index"]
            .iter()
            .find_map(|k| e[*k].as_u64())
            .unwrap_or(0);
        let delta = &e["delta"];
        let text = match kind {
            "response.output_text.delta" | "response.refusal.delta" => delta.as_str(),
            "content_block_delta" | "contentBlockDelta" => delta["text"].as_str(),
            _ => None,
        };
        if let Some(text) = text {
            self.emit(json!({"content":text}), None, out);
        }
        let begin = match kind {
            "content_block_start" if e["content_block"]["type"] == "tool_use" => {
                Some((&e["content_block"], "id"))
            }
            "contentBlockStart" if e["start"]["toolUse"].is_object() => {
                Some((&e["start"]["toolUse"], "toolUseId"))
            }
            "response.output_item.added" if e["item"]["type"] == "function_call" => {
                Some((&e["item"], "call_id"))
            }
            _ => None,
        };
        if let Some((call, field)) = begin {
            self.has_tools = true;
            let slot = self.tools.len();
            self.tools.insert(
                index,
                ToolBlock {
                    slot,
                    has_arguments: false,
                },
            );
            let mut tc = tool(&call[field], &call["name"], String::new());
            tc["index"] = json!(slot);
            self.emit(json!({"tool_calls":[tc]}), None, out);
        }
        let args = match kind {
            "response.function_call_arguments.delta" => delta.as_str(),
            "contentBlockDelta" => delta["toolUse"]["input"].as_str(),
            "content_block_delta" => delta["partial_json"].as_str(),
            _ => None,
        };
        let closing = matches!(kind, "content_block_stop" | "contentBlockStop");
        let args = if closing
            && self
                .tools
                .get(&index)
                .is_some_and(|block| !block.has_arguments)
        {
            Some("{}")
        } else {
            args
        };
        if let Some(piece) = args {
            let block = self
                .tools
                .get_mut(&index)
                .ok_or("Arguments arrived before a tool name.")?;
            block.has_arguments |= !piece.is_empty();
            let slot = block.slot;
            self.emit(
                json!({"tool_calls":[{"index":slot,"function":{"arguments":piece}}]}),
                None,
                out,
            );
        }
        match kind {
            "message_delta" => self.reason = delta["stop_reason"].as_str().map(String::from),
            "message_stop" => self.ended = true,
            "messageStop" => {
                let reason = e["stopReason"]
                    .as_str()
                    .ok_or("Missing Converse stop reason.")?;
                self.reason = Some(reason.into());
                self.ended = true;
            }
            "metadata" if self.api == Api::Converse => {
                self.metadata_received = self.ended && e["usage"].is_object();
            }
            "response.completed" | "response.incomplete" => {
                self.reason = Some(responses_stop(&e["response"])?.into());
                self.ended = true;
            }
            _ => {}
        }
        Ok(())
    }

    pub fn end(&mut self) -> Result<Vec<Value>, String> {
        if !self.ended {
            return Err("Bedrock reply ended before the final event.".into());
        }
        let reason = finish(self.reason.as_deref().unwrap_or("stop"), self.has_tools)?;
        if self.api == Api::Converse && !self.metadata_received {
            return Err("ConverseStream ended before usage metadata.".into());
        }
        let mut out = Vec::new();
        let tail = self.answer.end();
        if !tail.is_empty() {
            self.emit(json!({"content":tail}), None, &mut out);
        }
        self.emit(json!({}), Some(reason), &mut out);
        Ok(out)
    }
}

#[cfg(test)]
#[path = "reply_tests.rs"]
mod tests;
