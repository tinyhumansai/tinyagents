//! Types shared by the Bedrock codecs and the model adapter.
use aws_smithy_eventstream::frame::MessageFrameDecoder;
use bytes::BytesMut;
use serde_json::Value;
use std::collections::BTreeMap;
use tinyinference_llm::model::ModelProfile;

/// A region-bound Bedrock model. Credentials stay outside serializable model requests.
#[derive(Clone)]
pub struct BedrockModel {
    pub(super) base: String,
    pub(super) model: String,
    pub(super) key: Option<String>,
    pub(super) http: reqwest::Client,
    pub(super) profile: ModelProfile,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Api {
    Chat,
    Responses,
    Messages,
    Invoke,
    Converse,
}

pub(super) struct Endpoint<'a> {
    pub base: &'a str,
    pub region: &'a str,
    pub mantle: bool,
}

pub(super) struct Request {
    pub api: Api,
    pub model: String,
    pub url: String,
    pub body: Value,
    pub stream: bool,
}

/// GPT-OSS on Runtime places reasoning before the answer in the text field.
#[derive(Default)]
pub(super) struct Answer {
    pub(super) prefix: Option<String>,
}

#[derive(Default)]
pub(super) struct ToolBlock {
    pub(super) id: String,
    pub(super) name: String,
    pub(super) fragments: String,
    pub(super) input: Option<Value>,
    pub(super) closed: bool,
}

#[derive(Default)]
pub(super) struct Replay(pub(super) BTreeMap<u64, Value>);

pub(super) struct Stream {
    pub(super) api: Api,
    pub(super) model: String,
    pub(super) pending: BytesMut,
    pub(super) frames: MessageFrameDecoder,
    pub(super) answer: Answer,
    pub(super) tools: BTreeMap<u64, ToolBlock>,
    pub(super) data: String,
    pub(super) replay: Replay,
    pub(super) counts: Value,
    pub(super) reason: Option<String>,
    pub(super) ended: bool,
    pub(super) mantle_oss_chat: bool,
    pub(super) metadata_received: bool,
}
