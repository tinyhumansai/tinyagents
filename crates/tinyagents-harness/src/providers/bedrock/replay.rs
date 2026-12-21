//! Carry opaque reasoning alongside the assistant message. Only the originating
//! Bedrock service, region, API and model may receive this provider extension.
use super::types::{Api, Replay, Request};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use tinyinference_llm::{ContentBlock, ModelResponse};

impl Replay {
    pub(super) fn capture(&mut self, api: Api, index: u64, item: &Value) -> Result<(), String> {
        match api {
            Api::Converse if item.get("reasoningContent").is_some() => {
                let content = &item["reasoningContent"];
                if !content["reasoningText"]["text"].is_string()
                    && !content["redactedContent"].is_string()
                {
                    return Err("Invalid Converse reasoning block.".into());
                }
                self.0.insert(index, json!({"reasoningContent":content}));
            }
            Api::Responses if item["type"] == "reasoning" => {
                self.0.insert(index, item.clone());
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn event(&mut self, api: Api, kind: &str, e: &Value) -> Result<(), String> {
        match (api, kind) {
            (Api::Responses, "response.output_item.done" | "response.output_item.added")
                if e["item"]["type"] == "reasoning" =>
            {
                let i = e["output_index"]
                    .as_u64()
                    .ok_or("Missing reasoning item index.")?;
                self.capture(api, i, &e["item"])?;
            }
            (Api::Responses, "response.completed" | "response.incomplete") => {
                if let Some(items) = e["response"]["output"].as_array() {
                    for (i, item) in items.iter().enumerate() {
                        self.capture(api, i as u64, item)?;
                    }
                }
            }
            (Api::Converse, "contentBlockDelta")
                if e["delta"].get("reasoningContent").is_some() =>
            {
                let i = e["contentBlockIndex"]
                    .as_u64()
                    .ok_or("Missing reasoning block index.")?;
                let delta = &e["delta"]["reasoningContent"];
                let block = &mut self.0.entry(i).or_default()["reasoningContent"];
                if let Some(redacted) = delta.get("redactedContent") {
                    // Fragments are independently base64 encoded and can have padding.
                    let mut bytes = STANDARD
                        .decode(block["redactedContent"].as_str().unwrap_or_default())
                        .map_err(|_| "Invalid redacted content.")?;
                    bytes.extend(
                        STANDARD
                            .decode(redacted.as_str().ok_or("Invalid redacted content.")?)
                            .map_err(|_| "Invalid redacted content.")?,
                    );
                    block["redactedContent"] = json!(STANDARD.encode(bytes));
                } else {
                    let key = if delta.get("signature").is_some() {
                        "signature"
                    } else {
                        "text"
                    };
                    let piece = delta[key]
                        .as_str()
                        .ok_or("Invalid Converse reasoning delta.")?;
                    let field = &mut block["reasoningText"][key];
                    match field {
                        Value::String(s) => s.push_str(piece),
                        _ => *field = json!(piece),
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn state(&self, wire: &Request) -> Option<Value> {
        if self.0.is_empty() {
            return None;
        }
        let root = wire.url.split('/').take(3).collect::<Vec<_>>().join("/");
        let items: Vec<_> = self.0.iter().collect();
        Some(json!({"origin":root,"api":format!("{:?}",wire.api),"model":wire.model,"items":items}))
    }

    pub(super) fn attach(&self, wire: &Request, response: &mut ModelResponse) {
        if let Some(state) = self.state(wire) {
            response
                .message
                .content
                .push(ContentBlock::ProviderExtension(
                    json!({"bedrock_replay":state}),
                ));
        }
    }
}

pub(super) fn check_target(state: &Value, root: &str, api: Api, model: &str) -> Result<(), String> {
    if !matches!(api, Api::Converse | Api::Responses)
        || state["origin"] != root
        || state["api"] != format!("{api:?}")
        || state["model"] != model
    {
        return Err("Bedrock reasoning belongs to another endpoint or model. Continue with the original model or start a new conversation.".into());
    }
    Ok(())
}

pub(super) fn insert(message: &Value, items: &mut Vec<Value>, start: usize) -> Result<(), String> {
    let Some(state) = message.get("bedrock_replay") else {
        return Ok(());
    };
    for entry in state["items"]
        .as_array()
        .ok_or("Invalid Bedrock reasoning history.")?
    {
        let index = entry[0].as_u64().ok_or("Invalid reasoning index.")? as usize;
        let block = &entry[1];
        if index > items.len() - start
            || !(match state["api"].as_str() {
                Some("Converse") => {
                    block["reasoningContent"].is_object()
                        && block.as_object().is_some_and(|o| o.len() == 1)
                }
                Some("Responses") => block["type"] == "reasoning",
                _ => false,
            })
        {
            return Err("Cannot reproduce Bedrock reasoning history.".into());
        }
        items.insert(start + index, block.clone());
    }
    Ok(())
}

#[cfg(test)]
#[path = "replay_tests.rs"]
mod tests;
