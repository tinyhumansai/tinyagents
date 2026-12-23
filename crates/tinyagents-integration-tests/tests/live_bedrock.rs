//! Billable Bedrock checks. Tool continuations use two requests.
mod common;

use serde_json::json;
use tinyagents_harness::BedrockModel;
use tinyinference_llm::message::{ImageRef, UserMessage};
use tinyinference_llm::model::collect_model_stream;
use tinyinference_llm::{ChatModel, ContentBlock, Message, ModelRequest, Result, ToolSchema};

fn picture() -> ContentBlock {
    ContentBlock::Image(ImageRef {
                    url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAIAAADYYG7QAAAAQUlEQVR4nO3OQQ0AMBAEofNvupWx8yBBAHf3YvYDISEhoZj9QEhISChmPxASEhKK2Q+EhISEYvYDISEhoZj9oB368AX3eWaj93YAAAAASUVORK5CYII=".into(),
                    mime_type: Some("image/png".into()),
                })
}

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
        max_tokens: Some(if mode.starts_with("tool") { 512 } else { 128 }),
        ..Default::default()
    };
    let prompt = match mode.as_str() {
        "tool" | "tool-image" | "tool-result" => {
            input.tools.push(ToolSchema::new(
                "locate",
                "Locate a city",
                json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}),
            ));
            Message::user(match mode.as_str() {
                "tool-image" => {
                    "Use locate with city Paris. Then reply with the color of the returned image."
                }
                "tool-result" => {
                    "Use locate with city Paris. Then reply with only the marker in the result."
                }
                _ => "Use locate now with city Paris.",
            })
        }
        "image" => Message::User(UserMessage {
            content: vec![
                ContentBlock::Text("In one word, what color is this?".to_string()),
                picture(),
            ],
        }),
        _ => Message::user("Reply only OK."),
    };
    input.messages.push(prompt);
    let call = |request| async {
        if std::env::var("BEDROCK_TEST_STREAM").as_deref() == Ok("1") {
            collect_model_stream(client.stream(&(), request).await?).await
        } else {
            client.invoke(&(), request).await
        }
    };
    let output = call(input.clone()).await?;
    match mode.as_str() {
        "tool" | "tool-image" | "tool-result" => {
            assert_eq!(output.finish_reason.as_deref(), Some("tool_calls"));
            assert_eq!(output.tool_calls().len(), 1);
            let tc = &output.tool_calls()[0];
            assert!(!tc.id.is_empty() && tc.name == "locate" && tc.arguments["city"] == "Paris");
            if mode == "tool" {
                return Ok(());
            }
            let mut result = Message::tool(&tc.id, "marker: CEDAR7359");
            let expected = if mode == "tool-image" {
                let Message::Tool(t) = &mut result else {
                    unreachable!()
                };
                t.content = vec![ContentBlock::Text("Sample".into()), picture()];
                "blue"
            } else {
                "cedar7359"
            };
            input
                .messages
                .extend([Message::Assistant(output.message), result]);
            let answer = call(input).await?;
            assert!(
                answer.tool_calls().is_empty() && answer.text().to_lowercase().contains(expected)
            );
        }
        "image" => assert!(output.text().to_lowercase().contains("blue")),
        _ => assert!(
            output.text().to_uppercase().contains("OK") && !output.text().contains("<reasoning>")
        ),
    }
    Ok(())
}
