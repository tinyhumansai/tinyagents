//! Amazon Bedrock adapters for the provider-neutral ChatModel interface.
//! See the module README for region, model and authentication examples.
mod calls;
mod convert;
mod replay;
mod reply;
mod request;
mod settings;
mod sign;
mod types;

pub use types::BedrockModel;

use async_trait::async_trait;
use futures::StreamExt;
use std::time::Duration;
use tinyinference_llm::model::{
    ChatModel, ModelProfile, ModelRequest, ModelResponse, ModelStream, ModelStreamItem,
    StreamAccumulator, budget,
};
use tinyinference_llm::{Error, InputModality, InputSource, Result};
use types::{Endpoint, Request, Stream};

impl BedrockModel {
    /// Use a Runtime model ID with an optional API prefix such as converse/ or invoke/.
    pub fn runtime(region: &str, model: &str) -> Result<Self> {
        Self::build(
            format!("https://bedrock-runtime.{region}.amazonaws.com/openai/v1"),
            model,
        )
    }

    /// Use Mantle Chat Completions, Responses or Messages.
    pub fn mantle(region: &str, model: &str) -> Result<Self> {
        Self::build(format!("https://bedrock-mantle.{region}.api.aws/v1"), model)
    }

    /// Use Mantle's alternate OpenAI route for models whose card specifies /openai/v1.
    pub fn mantle_openai(region: &str, model: &str) -> Result<Self> {
        Self::build(
            format!("https://bedrock-mantle.{region}.api.aws/openai/v1"),
            model,
        )
    }

    fn build(base: String, model: &str) -> Result<Self> {
        let ep =
            Endpoint::parse(&base).ok_or_else(|| Error::Validation("Invalid AWS region".into()))?;
        let provider = if ep.mantle {
            "bedrock-mantle"
        } else {
            "bedrock"
        };
        let wire = ep
            .prepare(serde_json::json!({"model": model}))
            .map_err(Error::Validation)?;
        let mut profile = ModelProfile {
            provider: Some(provider.into()),
            model: Some(model.into()),
            tool_calling: true,
            streaming: true,
            streaming_tool_chunks: true,
            ..Default::default()
        };
        profile.modalities.image_in = wire.model.contains("anthropic.claude-")
            || wire.model.contains("amazon.nova-lite")
            || wire.model.contains("amazon.nova-pro")
            || wire.model.contains("openai.gpt-5");
        Ok(Self {
            base,
            model: model.into(),
            key: std::env::var("AWS_BEARER_TOKEN_BEDROCK")
                .ok()
                .filter(|v| !v.is_empty()),
            http: reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(transport_error)?,
            profile,
        })
    }

    /// Override the environment's API key for this instance. Use None for IAM.
    pub fn with_api_key(mut self, key: Option<String>) -> Self {
        self.key = key.filter(|k| !k.is_empty());
        self
    }

    /// Override image support when an inference profile hides the underlying model ID.
    pub fn with_image_input(mut self, enabled: bool) -> Self {
        self.profile.modalities.image_in = enabled;
        self
    }

    async fn send(
        &self,
        input: &ModelRequest,
        stream: bool,
    ) -> Result<(Request, reqwest::Response)> {
        if tinyinference_llm::network_models_denied() {
            return Err(Error::Validation(
                "Network-backed models are disabled".into(),
            ));
        }
        let ep = Endpoint::parse(&self.base)
            .ok_or_else(|| Error::Validation("Invalid Bedrock address".into()))?;
        let wire = ep.request(input, &self.model, stream)?;
        let body = wire.body.to_string();
        let headers = ep
            .headers(wire.api, &wire.url, Some(&body), self.key.as_deref())
            .await
            .map_err(Error::Model)?;
        let mut request = self
            .http
            .post(&wire.url)
            .body(body)
            .timeout(Duration::from_millis(input.timeout_ms.unwrap_or(120_000)));
        if wire.stream {
            let accept = if matches!(wire.api, types::Api::Invoke | types::Api::Converse) {
                "application/vnd.amazon.eventstream"
            } else {
                "text/event-stream"
            };
            request = request.header("accept", accept);
        }
        for (name, value) in headers {
            request = request.header(name, value);
        }
        budget::before_physical_attempt()?;
        let response = request.send().await.map_err(transport_error)?;
        if !response.status().is_success() {
            let status = response.status();
            let reason = response
                .json::<serde_json::Value>()
                .await
                .unwrap_or_default();
            let detail = reason
                .pointer("/error/message")
                .or_else(|| reason.get("message"))
                .and_then(|m| m.as_str())
                .unwrap_or("");
            return Err(Error::Model(format!(
                "Bedrock {status}: {}",
                detail.chars().take(320).collect::<String>()
            )));
        }
        Ok((wire, response))
    }
}

fn transport_error(e: reqwest::Error) -> Error {
    Error::Model(e.without_url().to_string())
}

#[async_trait]
impl<State: Send + Sync> ChatModel<State> for BedrockModel {
    fn profile(&self) -> Option<&ModelProfile> {
        Some(&self.profile)
    }

    fn supports_input(
        &self,
        modality: InputModality,
        mime_type: &str,
        source: InputSource,
    ) -> bool {
        self.profile.modalities.image_in
            && matches!(
                (modality, source),
                (InputModality::Image, InputSource::Base64)
            )
            && matches!(
                mime_type,
                "image/png" | "image/jpeg" | "image/webp" | "image/gif"
            )
    }

    fn tracks_physical_attempts(&self) -> bool {
        true
    }

    async fn invoke(&self, _: &State, input: ModelRequest) -> Result<ModelResponse> {
        let (wire, response) = self.send(&input, false).await?;
        let json = reply::completion(&wire, &response.bytes().await.map_err(transport_error)?)
            .map_err(Error::Model)?;
        let result = convert::complete(&json)?.inherit_correlation(input.correlation);
        Ok(result)
    }

    async fn stream(&self, _: &State, input: ModelRequest) -> Result<ModelStream> {
        let (wire, response) = self.send(&input, true).await?;
        let correlation = input.correlation;
        let metadata = correlation.clone();
        let events = async_stream::stream! {
            yield ModelStreamItem::Started;
            let mut chunks = response.bytes_stream();
            let mut decoder = Stream::new(&wire);
            let mut acc = StreamAccumulator::new();
            let mut calls = std::collections::HashMap::new();
            let mut finish = None;
            loop {
                let (done, events) = match chunks.next().await {
                    Some(Ok(bytes)) => (false, decoder.feed(&bytes)),
                    Some(Err(error)) => {
                        yield ModelStreamItem::Failed(transport_error(error).to_string());
                        return;
                    }
                    None => (true, decoder.end()),
                };
                let events = match events {
                    Ok(events) => events,
                    Err(error) => {
                        yield ModelStreamItem::Failed(error);
                        return;
                    }
                };
                for event in events {
                    if let Some(reason) = event.pointer("/choices/0/finish_reason").and_then(|v| v.as_str()) {
                        finish = Some(reason.to_string());
                    }
                    match convert::fragments(&event, &mut calls) {
                        Ok(parts) => for item in parts {
                            acc.push(&item);
                            yield item;
                        },
                        Err(error) => {
                            yield ModelStreamItem::Failed(error.to_string());
                            return;
                        }
                    }
                }
                if done {
                    break;
                }
            }
            match acc.finish() {
                Ok(mut response) => {
                    decoder.replay.attach(&wire, &mut response);
                    response.finish_reason = finish;
                    yield ModelStreamItem::Completed(response.inherit_correlation(correlation));
                }
                Err(error) => yield ModelStreamItem::Failed(error.to_string()),
            }
        };
        let stream = ModelStream::new(Box::pin(events));
        Ok(if let Some(value) = metadata {
            stream.with_correlation(value)
        } else {
            stream
        })
    }
}

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;
