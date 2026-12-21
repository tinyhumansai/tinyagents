//! Keep all tool calls private until the whole reply is safe to execute.
use super::types::{Api, Stream, ToolBlock};
use serde_json::{Value, json};
use std::collections::HashSet;

fn object(s: &str) -> Result<Value, String> {
    let input: Value = serde_json::from_str(s).map_err(|_| "Invalid Bedrock tool JSON.")?;
    if !input.is_object() {
        return Err("Expected a JSON object for Bedrock tool arguments.".into());
    }
    Ok(input)
}

fn required(v: &Value) -> Result<&str, String> {
    v.as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Missing tool ID, name or arguments.".into())
}

pub(super) fn validate(calls: &[Value]) -> Result<(), String> {
    let mut seen = HashSet::new();
    for call in calls {
        if !seen.insert(required(&call["id"])?) {
            return Err("Duplicate Bedrock tool call ID.".into());
        }
        required(&call["function"]["name"])?;
        object(required(&call["function"]["arguments"])?)?;
    }
    Ok(())
}

impl ToolBlock {
    fn append(&mut self, piece: &Value) -> Result<(), String> {
        if self.closed {
            return Err("Tool arguments arrived after block close.".into());
        }
        self.fragments.push_str(
            piece
                .as_str()
                .ok_or("Expected a string tool argument delta.")?,
        );
        Ok(())
    }

    fn reconcile(&mut self, args: &Value) -> Result<(), String> {
        let input = object(required(args)?)?;
        if self.input.as_ref().is_some_and(|old| old != &input) {
            return Err("Conflicting Bedrock tool arguments.".into());
        }
        self.input = Some(input);
        Ok(())
    }

    fn response_item(&mut self, item: &Value) -> Result<(), String> {
        let id = required(&item["call_id"])?;
        let name = required(&item["name"])?;
        if !self.id.is_empty() && (self.id != id || self.name != name) {
            return Err("Conflicting Responses tool identity.".into());
        }
        self.id = id.into();
        self.name = name.into();
        if let Some(args) = item.get("arguments").filter(|a| *a != "") {
            self.reconcile(args)?;
        }
        Ok(())
    }
}

impl Stream {
    pub(super) fn chat_calls(&mut self, calls: &Value) -> Result<(), String> {
        for call in calls.as_array().ok_or("Invalid Chat tool calls.")? {
            let index = call["index"].as_u64().ok_or("Missing Chat tool index.")?;
            let block = self.tools.entry(index).or_default();
            if let Some(id) = call.get("id").filter(|v| !v.is_null() && *v != "") {
                if !block.id.is_empty() {
                    return Err("Reused Chat tool index.".into());
                }
                block.id = required(id)?.into();
            }
            let function = &call["function"];
            if let Some(name) = function.get("name").filter(|v| !v.is_null() && *v != "") {
                let name = required(name)?;
                if !block.name.is_empty() && block.name != name {
                    return Err("Changed Chat tool name.".into());
                }
                block.name = name.into();
            }
            if let Some(piece) = function.get("arguments") {
                block.append(piece)?;
            }
        }
        Ok(())
    }

    pub(super) fn tool_event(&mut self, kind: &str, e: &Value) -> Result<(), String> {
        let index = || {
            ["index", "contentBlockIndex", "output_index"]
                .iter()
                .find_map(|k| e[*k].as_u64())
                .ok_or("Missing Bedrock tool block index.")
        };
        let start = match kind {
            "content_block_start" if e["content_block"]["type"] == "tool_use" => {
                Some((&e["content_block"], "id"))
            }
            "contentBlockStart" if e["start"].get("toolUse").is_some() => {
                Some((&e["start"]["toolUse"], "toolUseId"))
            }
            "response.output_item.added" if e["item"]["type"] == "function_call" => {
                Some((&e["item"], "call_id"))
            }
            _ => None,
        };
        if let Some((call, field)) = start {
            let mut block = ToolBlock {
                id: required(&call[field])?.into(),
                name: required(&call["name"])?.into(),
                ..Default::default()
            };
            if field == "call_id" {
                block.response_item(call)?;
            } else if let Some(input) = call.get("input") {
                if !input.is_object() {
                    return Err("Invalid initial tool input.".into());
                }
                if input != &json!({}) {
                    block.input = Some(input.clone());
                }
            }
            if self.tools.insert(index()?, block).is_some() {
                return Err("Reused Bedrock tool block index.".into());
            }
        }
        let delta = &e["delta"];
        let args = match kind {
            "response.function_call_arguments.delta" => Some(delta),
            "contentBlockDelta" if delta.get("toolUse").is_some() => {
                Some(&delta["toolUse"]["input"])
            }
            "content_block_delta"
                if delta["type"] == "input_json_delta" || delta.get("partial_json").is_some() =>
            {
                Some(&delta["partial_json"])
            }
            _ => None,
        };
        if let Some(piece) = args {
            self.tools
                .get_mut(&index()?)
                .ok_or("Arguments arrived before a tool name.")?
                .append(piece)?;
        }
        match kind {
            "content_block_stop" | "contentBlockStop" => {
                if let Some(block) = self.tools.get_mut(&index()?) {
                    if block.closed {
                        return Err("Duplicate tool block close.".into());
                    }
                    block.closed = true;
                    if block.fragments.is_empty() && block.input.is_none() {
                        block.input = Some(json!({}));
                    }
                }
            }
            "response.function_call_arguments.done" => {
                self.tools
                    .get_mut(&index()?)
                    .ok_or("Missing Responses tool start.")?
                    .reconcile(&e["arguments"])?;
            }
            "response.output_item.done" if e["item"]["type"] == "function_call" => {
                self.tools
                    .entry(index()?)
                    .or_default()
                    .response_item(&e["item"])?;
            }
            "response.completed" => {
                if let Some(items) = e["response"]["output"].as_array() {
                    for (i, item) in items.iter().enumerate() {
                        if item["type"] == "function_call" {
                            self.tools
                                .entry(i as u64)
                                .or_default()
                                .response_item(item)?;
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn validated_calls(&self) -> Result<Vec<Value>, String> {
        let mut calls = Vec::new();
        for (index, block) in self.tools.values().enumerate() {
            if !matches!(self.api, Api::Chat | Api::Responses) && !block.closed {
                return Err("Unclosed Bedrock tool block.".into());
            }
            let args = if block.fragments.is_empty() {
                block
                    .input
                    .as_ref()
                    .ok_or("Missing Bedrock tool arguments.")?
                    .to_string()
            } else {
                if let Some(whole) = &block.input
                    && object(&block.fragments)? != *whole
                {
                    return Err("Inconsistent Bedrock tool arguments.".into());
                }
                block.fragments.clone()
            };
            calls.push(json!({"index":index,"id":block.id,"type":"function","function":{"name":block.name,"arguments":args}}));
        }
        validate(&calls)?;
        Ok(calls)
    }
}
