//! One billable request to a selected Bedrock endpoint, using API keys or IAM.
mod common;

use serde_json::json;
use tinyagents_harness::BedrockModel;
use tinyinference_llm::message::{ImageRef, UserMessage};
use tinyinference_llm::model::collect_model_stream;
use tinyinference_llm::{ChatModel, ContentBlock, Message, ModelRequest, Result, ToolSchema};

#[tokio::test]
#[ignore = "network: set TINYAGENTS_LIVE=1 and run with --ignored"]
async fn live_bedrock() -> Result<()> {
    if !common::live::require_live(&["AWS_REGION", "BEDROCK_TEST_SURFACE", "BEDROCK_TEST_MODEL"]) {
        return Ok(());
    }
    let surface = std::env::var("BEDROCK_TEST_SURFACE").unwrap();
    let (service, api) = surface.split_once('-').unwrap();
    let name = format!("{api}/{}", std::env::var("BEDROCK_TEST_MODEL").unwrap());
    let region = std::env::var("AWS_REGION").unwrap();
    let client = match service {
        "runtime" => BedrockModel::runtime(&region, &name)?,
        "mantle" => BedrockModel::mantle(&region, &name)?,
        _ => panic!("Select runtime or mantle"),
    };
    let mode = std::env::var("BEDROCK_TEST_MODE").unwrap_or_default();
    let mut input = ModelRequest {
        max_tokens: Some(if mode == "tool" { 512 } else { 128 }),
        ..Default::default()
    };
    let prompt = match mode.as_str() {
        "tool" => {
            input.tools.push(ToolSchema::new(
                "locate",
                "Locate a city",
                json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}),
            ));
            Message::user("Use locate now with city Paris.")
        }
        "image" => Message::User(UserMessage {
            content: vec![
                ContentBlock::Text("In one word, what color is this?".to_string()),
                ContentBlock::Image(ImageRef {
                    url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAIAAADYYG7QAAAAQUlEQVR4nO3OQQ0AMBAEofNvupWx8yBBAHf3YvYDISEhoZj9QEhISChmPxASEhKK2Q+EhISEYvYDISEhoZj9oB368AX3eWaj93YAAAAASUVORK5CYII=".into(),
                    mime_type: Some("image/png".into()),
                }),
            ],
        }),
        _ => Message::user("Reply only OK."),
    };
    input.messages.push(prompt);
    let output = if std::env::var("BEDROCK_TEST_STREAM").as_deref() == Ok("1") {
        collect_model_stream(client.stream(&(), input).await?).await?
    } else {
        client.invoke(&(), input).await?
    };
    match mode.as_str() {
        "tool" => assert!(
            output
                .tool_calls()
                .iter()
                .any(|c| c.name == "locate" && c.arguments["city"] == "Paris")
        ),
        "image" => assert!(output.text().to_lowercase().contains("blue")),
        _ => assert!(
            output.text().to_uppercase().contains("OK") && !output.text().contains("<reasoning>")
        ),
    }
    Ok(())
}
