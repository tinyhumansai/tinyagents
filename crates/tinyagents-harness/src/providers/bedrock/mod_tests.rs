use super::*;
use serde_json::json;
use tinyinference_llm::message::{ImageRef, UserMessage};
use tinyinference_llm::model::collect_model_stream;
use tinyinference_llm::{ContentBlock, Message, ToolSchema};

const RUNTIME: &str = "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1";
const MANTLE: &str = "https://bedrock-mantle.us-east-1.api.aws/v1";

#[test]
fn mantle_hosted_gpt_uses_its_model_path() {
    let ep = Endpoint::parse(MANTLE).unwrap();
    for (model, path) in [
        ("chat/openai.gpt-5.4", "/openai/v1/chat/completions"),
        ("responses/openai.gpt-6.2-astra", "/openai/v1/responses"),
        ("chat/openai.gpt-oss-20b", "/v1/chat/completions"),
    ] {
        for stream in [false, true] {
            let req = ep
                .prepare(json!({"model": model, "stream": stream}))
                .unwrap();
            assert_eq!(
                req.url,
                format!("https://bedrock-mantle.us-east-1.api.aws{path}")
            );
        }
    }
}

#[test]
fn restrict_destinations_and_preserve_profile_arns() {
    for bad in [
        "https://bedrock-runtime.us-east-1.example.com/openai/v1",
        "https://bedrock-mantle.us-east-1.api.aws.evil.test/v1",
        "https://bedrock-runtime.foo@evil.aws.amazon.com/openai/v1",
        "http://bedrock-mantle.us-east-1.api.aws/v1",
    ] {
        assert!(Endpoint::parse(bad).is_none());
    }
    let body = json!({"model":"converse/arn:aws:bedrock:us-east-1:123456789012:inference-profile/example:0"});
    let wire = Endpoint::parse(RUNTIME)
        .unwrap()
        .prepare(body.clone())
        .unwrap();
    assert!(
        wire.url
            .ends_with("inference-profile%2Fexample%3A0/converse")
    );
    assert!(Endpoint::parse(MANTLE).unwrap().prepare(body).is_err());
}

#[test]
fn all_endpoints_preserve_tools_pictures_and_history() {
    for (host, api, path) in [
        (RUNTIME, "invoke", "/invoke-with-response-stream"),
        (RUNTIME, "converse", "/converse-stream"),
        (RUNTIME, "messages", "/anthropic/v1/messages"),
        (RUNTIME, "chat", "/openai/v1/chat/completions"),
        (RUNTIME, "responses", "/openai/v1/responses"),
        (MANTLE, "messages", "/anthropic/v1/messages"),
        (MANTLE, "chat", "/v1/chat/completions"),
        (MANTLE, "responses", "/v1/responses"),
    ] {
        let input = json!({
            "model":format!("{api}/us.anthropic.claude-haiku-4-5-20251001-v1:0"),"stream":true,
            "tools":[{"type":"function","function":{"name":"locate","description":"find","parameters":{"type":"object"}}}],
            "messages":[
                {"role":"system","content":"task"},
                {"role":"user","content":[{"type":"text","text":"question"},{"type":"image_url","image_url":{"url":"data:image/png;base64,YWJj"}}]},
                {"role":"assistant","tool_calls":[{"id":"call-1","function":{"name":"locate","arguments":"{\"city\":\"Paris\"}"}}]},
                {"role":"tool","tool_call_id":"call-1","content":"result"}
            ]
        });
        let req = Endpoint::parse(host).unwrap().prepare(input).unwrap();
        assert!(req.url.ends_with(path));
        let body = req.body.to_string();
        for part in [
            "task", "question", "YWJj", "locate", "call-1", "Paris", "result",
        ] {
            assert!(body.contains(part), "{api} missing {part}");
        }
        if api == "responses" {
            assert_eq!(req.body["store"], false);
        }
    }
}

#[test]
fn responses_tool_output_round_trip_and_truncated_stream() {
    let wire = Endpoint::parse(RUNTIME)
        .unwrap()
        .prepare(json!({"model":"responses/us.openai.gpt-5.4"}))
        .unwrap();
    let output = json!({"status":"completed","output":[
        {"type":"function_call","name":"locate","call_id":"c1","arguments":"{\"city\":\"Paris\"}"}
    ],"usage":{"input_tokens":4,"output_tokens":3}});
    let v = reply::completion(&wire, output.to_string().as_bytes()).unwrap();
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["id"], "c1");
    assert_eq!(v["usage"]["total_tokens"], 7);
    let mut stream = Stream::new(&wire);
    let mut result = Vec::new();
    for byte in "data: {\"type\":\"response.output_text.delta\",\"delta\":\"你好\"}\n\n".bytes() {
        result.extend(stream.feed(&[byte]).unwrap());
    }
    assert!(result[0]["choices"][0]["delta"]["content"] == "你好");
    assert!(stream.end().is_err());
}

#[test]
fn runtime_reasoning_tags_cross_stream_boundaries() {
    let wire = Endpoint::parse(RUNTIME)
        .unwrap()
        .prepare(json!({"model":"chat/openai.gpt-oss-20b-1:0","stream":true}))
        .unwrap();
    let mut stream = Stream::new(&wire);
    let mut result = Vec::new();
    for piece in ["<rea", "soning>fixture</reas", "oning>answer"] {
        let e = json!({"choices":[{"delta":{"content":piece}}]});
        result.extend(stream.feed(format!("data: {e}\n\n").as_bytes()).unwrap());
    }
    stream.feed(b"data: [DONE]\n\n").unwrap();
    result.extend(stream.end().unwrap());
    let body = json!(result).to_string();
    assert!(body.contains("answer") && !body.contains("fixture"));
}
#[test]
fn input_maps_tool_choice_and_result_id() {
    let input = ModelRequest {
        messages: vec![
            Message::system("test"),
            Message::user("question"),
            Message::tool("c", "answer"),
        ],
        tools: vec![ToolSchema::new(
            "lookup",
            "description",
            json!({"type":"object"}),
        )],
        tool_choice: tinyinference_llm::model::ToolChoice::Required,
        max_tokens: Some(23),
        ..Default::default()
    };
    let value = convert::payload(&input, "m", true).unwrap();
    assert_eq!(value["tools"][0]["function"]["name"], "lookup");
    assert_eq!(value["tool_choice"], "required");
    assert_eq!(value["max_tokens"], 23);
    assert_eq!(value["messages"][2]["tool_call_id"], "c");
}

#[test]
fn streamed_tool_arguments_keep_their_id_and_usage() {
    let mut calls = std::collections::HashMap::new();
    let mut acc = StreamAccumulator::new();
    for event in [
        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"abc","function":{"name":"locate","arguments":""}}]}}]}),
        json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"Paris\"}"}}]}}],"usage":{"prompt_tokens":2,"completion_tokens":5}}),
    ] {
        for item in convert::fragments(&event, &mut calls).unwrap() {
            acc.push(&item);
        }
    }
    let complete = acc.finish().unwrap();
    assert_eq!(complete.tool_calls()[0].arguments["city"], "Paris");
    assert_eq!(complete.tool_calls()[0].id, "abc");
    assert_eq!(complete.usage.unwrap().total_tokens, 7);
}

#[tokio::test]
#[ignore = "one billable request to the selected AWS service"]
async fn live_bedrock() -> Result<()> {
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
    input.messages.push(match mode.as_str(){
        "tool"=>{
            input.tools.push(ToolSchema::new("locate","Locate a city",json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})));
            Message::user("Use locate now with city Paris.")
        },
        "image"=>Message::User(UserMessage{content:vec![
            ContentBlock::Text("In one word, what color is this?".to_string()),
            ContentBlock::Image(ImageRef{url:"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAIAAADYYG7QAAAAQUlEQVR4nO3OQQ0AMBAEofNvupWx8yBBAHf3YvYDISEhoZj9QEhISChmPxASEhKK2Q+EhISEYvYDISEhoZj9oB368AX3eWaj93YAAAAASUVORK5CYII=".into(),mime_type:Some("image/png".into())})
        ]}),
        _=>Message::user("Reply only OK."),
    });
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
