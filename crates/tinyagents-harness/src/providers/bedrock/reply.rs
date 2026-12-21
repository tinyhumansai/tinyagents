//! Present AWS event frames and SSE as the app's Chat Completions stream.
//! Errors and truncated replies stop the turn before a tool can run.
use super::calls;
use super::types::{Answer, Api, Replay, Request, Stream};
use aws_smithy_eventstream::frame::{DecodedFrame, MessageFrameDecoder};
use base64::{Engine, engine::general_purpose::STANDARD};
use bytes::BytesMut;
use serde_json::{Value, json};

const MAX_SSE_LINE: usize = 1024 * 1024;

fn finish(reason: &str, tools: bool) -> Result<&'static str, String> {
    match (reason, tools) {
        ("tool_use" | "tool_calls" | "completed", true) => Ok("tool_calls"),
        ("end_turn" | "stop" | "stop_sequence" | "completed", false) => Ok("stop"),
        (
            "max_tokens" | "max_output_tokens" | "length" | "model_context_window_exceeded",
            false,
        ) => Ok("length"),
        _ => Err(format!("Unexpected Bedrock stop reason: {reason}")),
    }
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
        Some("completed") => Ok("completed"),
        Some("incomplete") if v["incomplete_details"]["reason"] == "max_output_tokens" => {
            Ok("length")
        }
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
        loop {
            let start = buffer.trim_start();
            if "<reasoning>".starts_with(start) {
                return String::new();
            }
            if !start.starts_with("<reasoning>") {
                return self.prefix.take().unwrap_or_default();
            }
            let Some((_, rest)) = start.split_once("</reasoning>") else {
                return String::new();
            };
            *buffer = rest.trim_start().to_owned();
        }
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
        let choice = &v["choices"][0];
        let msg = &choice["message"];
        if msg.get("bedrock_replay").is_some() {
            return Err("Unexpected Chat replay metadata.".into());
        }
        if !msg["refusal"].is_null() {
            return Err("Bedrock refused the response.".into());
        }
        if !msg.is_object() || (!msg["content"].is_null() && !msg["content"].is_string()) {
            return Err("Invalid Chat message.".into());
        }
        let tools = &msg["tool_calls"];
        let batch = if tools.is_null() {
            &[][..]
        } else {
            tools
                .as_array()
                .ok_or("Invalid Chat tool calls.")?
                .as_slice()
        };
        calls::validate(batch)?;
        let reason = finish(
            choice["finish_reason"]
                .as_str()
                .ok_or("Missing Chat finish reason.")?,
            !batch.is_empty(),
        )?;
        v["choices"][0]["finish_reason"] = json!(reason);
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
    let mut replay = Replay::default();
    for (index, part) in parts
        .as_array()
        .ok_or("Missing Bedrock output.")?
        .iter()
        .enumerate()
    {
        replay.capture(req.api, index as u64, part)?;
        if part.get("text").is_some() || part["type"] == "text" {
            text.push_str(part["text"].as_str().ok_or("Invalid Bedrock text block.")?);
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
                part["arguments"]
                    .as_str()
                    .ok_or("Invalid Responses arguments.")?
                    .into(),
            ));
        } else if part["type"] == "message" {
            for block in part["content"]
                .as_array()
                .ok_or("Invalid Responses message.")?
            {
                if block.get("refusal").is_some() {
                    return Err("Bedrock refused the response.".into());
                }
                text.push_str(block["text"].as_str().ok_or("Invalid Responses text.")?);
            }
        } else if part.get("reasoningContent").is_none()
            && !matches!(
                part["type"].as_str(),
                Some("reasoning" | "thinking" | "redacted_thinking")
            )
        {
            return Err("Unsupported Bedrock output block.".into());
        }
    }
    calls::validate(&calls)?;
    let reason = finish(stop, !calls.is_empty())?;
    let mut message = json!({"role":"assistant","content":text});
    if let Some(state) = replay.state(req) {
        message["bedrock_replay"] = state;
    }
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
            tools: Default::default(),
            data: String::new(),
            replay: Replay::default(),
            counts: json!({}),
            reason: None,
            ended: false,
            mantle_oss_chat: req.api == Api::Chat
                && req.url.starts_with("https://bedrock-mantle.")
                && req.model.starts_with("openai.gpt-oss-"),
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
                    .trim_end_matches('\r');
                if let Some(data) = line.strip_prefix("data:") {
                    let data = data.strip_prefix(' ').unwrap_or(data);
                    if self.data.len() + data.len() + 1 > MAX_SSE_LINE {
                        return Err("Bedrock SSE event exceeds 1 MiB.".into());
                    }
                    self.data.push_str(data);
                    self.data.push('\n');
                } else if line.is_empty() && !self.data.is_empty() {
                    let data = std::mem::take(&mut self.data);
                    if data.trim() == "[DONE]" {
                        if self.api == Api::Chat {
                            self.ended = true;
                        }
                    } else {
                        let event = serde_json::from_str(&data).map_err(|e| e.to_string())?;
                        self.event("", &event, &mut out)?;
                    }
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
        if self.ended && kind != "metadata" {
            return Err("Unexpected data after Bedrock completion.".into());
        }
        for u in [&e["usage"], &e["message"]["usage"], &e["response"]["usage"]] {
            if let (Some(dst), Some(src)) = (self.counts.as_object_mut(), u.as_object()) {
                dst.extend(src.clone());
            }
        }
        if self.api == Api::Chat {
            let Some(choice) = e.pointer("/choices/0") else {
                // Mantle GPT-OSS can end cleanly after the requested usage
                // event. It sends no [DONE] in that variant.
                if self.mantle_oss_chat
                    && self.reason.is_some()
                    && e["choices"].as_array().is_some_and(Vec::is_empty)
                    && e["usage"]["prompt_tokens"].is_u64()
                    && e["usage"]["completion_tokens"].is_u64()
                {
                    self.ended = true;
                }
                return Ok(());
            };
            let mut delta = choice["delta"].clone();
            if self.reason.is_some() {
                return Err("Chat data after finish.".into());
            }
            if !delta["content"].is_null() {
                let t = delta["content"]
                    .as_str()
                    .ok_or("Invalid Chat text delta.")?;
                delta["content"] = json!(self.answer.push(t));
            }
            if !delta["tool_calls"].is_null() {
                self.chat_calls(&delta["tool_calls"])?;
                delta.as_object_mut().unwrap().remove("tool_calls");
            }
            if !delta["refusal"].is_null() {
                return Err("Bedrock refused the response.".into());
            }
            if let Some(reason) = choice["finish_reason"].as_str() {
                self.reason = Some(reason.into());
            }
            if !delta.is_null() {
                self.emit(delta, None, out);
            }
            return Ok(());
        }

        let delta = &e["delta"];
        let text = match kind {
            "response.refusal.delta" => return Err("Bedrock refused the response.".into()),
            "response.output_text.delta" => Some(delta),
            "content_block_delta" | "contentBlockDelta"
                if delta.get("text").is_some() || delta["type"] == "text_delta" =>
            {
                Some(&delta["text"])
            }
            _ => None,
        };
        if let Some(piece) = text {
            let text = piece.as_str().ok_or("Invalid Bedrock text delta.")?;
            self.emit(json!({"content":text}), None, out);
        }
        self.replay.event(self.api, kind, e)?;
        self.tool_event(kind, e)?;
        match kind {
            "message_delta" if matches!(self.api, Api::Messages | Api::Invoke) => {
                self.reason = delta["stop_reason"].as_str().map(String::from)
            }
            "message_stop" if matches!(self.api, Api::Messages | Api::Invoke) => self.ended = true,
            "messageStop" if matches!(self.api, Api::Converse | Api::Invoke) => {
                let reason = e["stopReason"]
                    .as_str()
                    .ok_or("Missing Converse stop reason.")?;
                self.reason = Some(reason.into());
                self.ended = true;
            }
            "metadata" if self.api == Api::Converse => {
                self.metadata_received = self.ended && e["usage"].is_object();
            }
            "response.completed" | "response.incomplete" if self.api == Api::Responses => {
                if kind == "response.incomplete" && e["response"]["status"] != "incomplete" {
                    return Err("Inconsistent Responses status.".into());
                }
                self.reason = Some(responses_stop(&e["response"])?.into());
                self.ended = true;
            }
            _ => {}
        }
        Ok(())
    }

    pub fn end(&mut self) -> Result<Vec<Value>, String> {
        if !self.ended || !self.data.is_empty() || !self.pending.is_empty() {
            return Err("Bedrock reply ended before the final event.".into());
        }
        let reason = finish(
            self.reason
                .as_deref()
                .ok_or("Missing Bedrock finish reason.")?,
            !self.tools.is_empty(),
        )?;
        if self.api == Api::Converse && !self.metadata_received {
            return Err("ConverseStream ended before usage metadata.".into());
        }
        let mut out = Vec::new();
        let tail = self.answer.end();
        if !tail.is_empty() {
            self.emit(json!({"content":tail}), None, &mut out);
        }
        let calls = self.validated_calls()?;
        if !calls.is_empty() {
            self.emit(json!({"tool_calls":calls}), None, &mut out);
        }
        self.emit(json!({}), Some(reason), &mut out);
        Ok(out)
    }
}

#[cfg(test)]
#[path = "reply_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "reply_safety_tests.rs"]
mod safety_tests;
