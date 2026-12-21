//! Apply generation settings once the model override and wire protocol are known.
use super::convert;
use super::types::{Api, Endpoint, Request};
use serde_json::{Map, json};
use tinyinference_llm::model::ResponseFormat;
use tinyinference_llm::{Error, Message, ModelRequest, Result};

impl Endpoint<'_> {
    pub(super) fn request(
        &self,
        input: &ModelRequest,
        default: &str,
        stream: bool,
    ) -> Result<Request> {
        let mut wire = self
            .prepare(convert::payload(input, default, stream)?)
            .map_err(Error::Validation)?;
        wire.generation(input)?;
        if let Some(format) = &input.response_format {
            wire.output_format(format, self.mantle)?;
        }
        Ok(wire)
    }
}

impl Request {
    fn generation(&mut self, input: &ModelRequest) -> Result<()> {
        let nested = self.api == Api::Converse
            || (self.api == Api::Invoke && self.model.contains("amazon.nova-"));
        let (top_p, stop) = match self.api {
            Api::Chat => ("top_p", "stop"),
            Api::Responses if !input.stop_sequences.is_empty() => {
                return Err(Error::Unsupported(
                    "Responses does not accept stop sequences.".into(),
                ));
            }
            _ if nested => ("topP", "stopSequences"),
            _ => ("top_p", "stop_sequences"),
        };
        let mut settings = Map::new();
        if let Some(reasoning) = input.reasoning.as_ref().filter(|r| !r.is_empty()) {
            let effort = reasoning.effort.map(|e| e.as_str());
            let unsupported = || {
                Error::Unsupported(format!(
                    "Unsupported reasoning settings for Bedrock {:?} model {}",
                    self.api, self.model
                ))
            };
            match self.api {
                Api::Chat | Api::Responses => {
                    if let Some(e) = effort {
                        if self.model.contains("openai.gpt-oss-")
                            && !matches!(e, "low" | "medium" | "high")
                        {
                            return Err(unsupported());
                        }
                    } else if reasoning.budget_tokens.is_some() {
                        return Err(unsupported());
                    }
                    if self.api == Api::Chat {
                        if reasoning.summary.is_some() {
                            return Err(unsupported());
                        }
                        settings.insert("reasoning_effort".into(), json!(effort));
                    } else {
                        let mut config = json!({});
                        if let Some(e) = effort {
                            config["effort"] = json!(e);
                        }
                        if let Some(summary) = &reasoning.summary {
                            config["summary"] = json!(summary);
                        }
                        settings.insert("reasoning".into(), config);
                    }
                }
                Api::Messages | Api::Invoke if !nested && reasoning.summary.is_none() => {
                    let thinking = match (effort, reasoning.budget_tokens) {
                        (Some("none"), None) => json!({"type":"disabled"}),
                        (None, Some(n)) => json!({"type":"enabled","budget_tokens":n}),
                        _ => return Err(unsupported()),
                    };
                    settings.insert("thinking".into(), thinking);
                }
                _ => return Err(unsupported()),
            }
        }
        if let Some(value) = input.temperature {
            settings.insert("temperature".into(), json!(value));
        }
        if let Some(value) = input.top_p {
            settings.insert(top_p.into(), json!(value));
        }
        if !input.stop_sequences.is_empty() {
            settings.insert(stop.into(), json!(input.stop_sequences));
        }
        if let Some(seed) = input.seed {
            if self.api != Api::Chat {
                return Err(Error::Unsupported(
                    "Only Chat supports a Bedrock seed.".into(),
                ));
            }
            settings.insert("seed".into(), json!(seed));
        }

        // Only permit protocol-specific knobs. Options cannot replace the model,
        // messages, token budget, stream flags, or an explicit typed setting.
        if !input.provider_options.is_null() {
            let options = input.provider_options.as_object().ok_or_else(|| {
                Error::Validation("Bedrock provider_options must be an object.".into())
            })?;
            for (key, value) in options {
                let supported = match self.api {
                    Api::Chat => matches!(
                        key.as_str(),
                        "temperature" | "top_p" | "stop" | "seed" | "reasoning_effort"
                    ),
                    Api::Responses => matches!(key.as_str(), "temperature" | "top_p" | "reasoning"),
                    Api::Messages | Api::Invoke if !nested => matches!(
                        key.as_str(),
                        "temperature" | "top_p" | "top_k" | "stop_sequences" | "thinking"
                    ),
                    _ => false,
                };
                if !supported {
                    return Err(Error::Unsupported(format!(
                        "Unsupported Bedrock {:?} option: {key}",
                        self.api
                    )));
                }
                if settings.insert(key.clone(), value.clone()).is_some() {
                    return Err(Error::Validation(format!(
                        "Duplicate Bedrock setting: {key}"
                    )));
                }
            }
        }
        let temperature = settings.contains_key("temperature");
        let nucleus = settings.contains_key(top_p);
        let sampling = temperature || nucleus || settings.contains_key("top_k");
        if let Some(thinking) = settings.get("thinking")
            && thinking["type"] != "disabled"
        {
            // Claude requires the original signed thinking blocks on tool
            // continuations. The adapter currently retains only visible text.
            let returning_results = input
                .messages
                .iter()
                .rev()
                .take_while(|message| !matches!(message, Message::Assistant(_)))
                .any(|message| matches!(message, Message::Tool(_)));
            if self.body.get("tools").is_some() || returning_results {
                return Err(Error::Unsupported(
                    "Claude thinking with tools requires signed thinking block replay. Disable thinking for tool calls and results.".into(),
                ));
            }
            if sampling {
                return Err(Error::Validation(
                    "Omit temperature, top_p and top_k when using Claude thinking.".into(),
                ));
            }
        }
        let claude = self.model.split_once("anthropic.claude-").map(|(_, id)| id);
        if sampling
            && (claude.is_some_and(|id| {
                id.starts_with("opus-4-7")
                    || id.starts_with("opus-4-8")
                    || id.split('-').nth(1) == Some("5")
            }) || self.model.contains("openai.gpt-6"))
        {
            return Err(Error::Unsupported(
                "This model does not support sampling controls.".into(),
            ));
        }
        if temperature
            && nucleus
            && claude.is_some_and(|id| id.contains("-4-5") || id.contains("-4-6"))
        {
            return Err(Error::Validation(
                "Choose either temperature or top_p for this Claude model.".into(),
            ));
        }
        for (key, value) in settings {
            if nested {
                self.body["inferenceConfig"][key] = value;
            } else {
                self.body[key] = value;
            }
        }
        Ok(())
    }

    fn output_format(&mut self, format: &ResponseFormat, mantle: bool) -> Result<()> {
        let oss = self.model.contains("openai.gpt-oss-");
        let openai = (oss && (self.api == Api::Chat || (mantle && self.api == Api::Responses)))
            || (self.api == Api::Responses && self.model.contains("openai.gpt-5.4"));
        let claude = self.model.contains("anthropic.claude-")
            && ["-4-5", "-4-6", "-4-7"]
                .iter()
                .any(|suffix| self.model.contains(suffix));
        let unsupported = || {
            Error::Unsupported(format!(
                "Unsupported response format for Bedrock {:?} model {}",
                self.api, self.model
            ))
        };
        let spec = match format {
            ResponseFormat::Text => return Ok(()),
            ResponseFormat::JsonObject if openai => json!({"type":"json_object"}),
            ResponseFormat::JsonObject => return Err(unsupported()),
            ResponseFormat::JsonSchema { name, schema } | ResponseFormat::Auto { name, schema } => {
                match self.api {
                    Api::Chat if openai => {
                        json!({"type":"json_schema","json_schema":{"name":name,"schema":schema,"strict":true}})
                    }
                    Api::Responses if openai => {
                        json!({"type":"json_schema","name":name,"schema":schema,"strict":true})
                    }
                    Api::Messages | Api::Invoke if claude => {
                        json!({"type":"json_schema","schema":schema})
                    }
                    Api::Converse if claude || oss => {
                        json!({"type":"json_schema","structure":{"jsonSchema":{"name":name,"schema":schema.to_string()}}})
                    }
                    _ => return Err(unsupported()),
                }
            }
        };
        match self.api {
            Api::Chat => self.body["response_format"] = spec,
            Api::Responses => self.body["text"]["format"] = spec,
            Api::Messages | Api::Invoke => self.body["output_config"]["format"] = spec,
            Api::Converse => self.body["outputConfig"]["textFormat"] = spec,
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "settings_tests.rs"]
mod tests;
