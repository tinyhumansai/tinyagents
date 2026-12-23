use super::*;
use serde_json::json;
use tinyinference_llm::{Message, ToolSchema};

const RUNTIME: &str = "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1";
const MANTLE: &str = "https://bedrock-mantle.us-east-1.api.aws/v1";

#[test]
fn opaque_profiles_can_opt_into_image_input() {
    let model = BedrockModel::runtime(
        "us-east-1",
        "converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
    )
    .unwrap();
    for (model, expected) in [(model.clone(), false), (model.with_image_input(true), true)] {
        let chat: &dyn ChatModel<()> = &model;
        assert_eq!(chat.profile().unwrap().modalities.image_in, expected);
        assert_eq!(
            chat.supports_input(InputModality::Image, "image/png", InputSource::Base64),
            expected
        );
    }
}

#[test]
fn replay_sections_and_json_without_host_records_or_reasoning() {
    use tinyinference_llm::ContentBlock;
    use tinyinference_llm::message::{CustomMessage, SystemMessage};

    let mut answer = Message::assistant("result ");
    let Message::Assistant(a) = &mut answer else {
        unreachable!()
    };
    a.content.push(ContentBlock::thinking("hidden"));
    a.content.push(ContentBlock::Json(json!({"ok":true})));
    let input = ModelRequest {
        messages: vec![
            Message::System(SystemMessage {
                content: vec![
                    ContentBlock::Json(json!(42)),
                    ContentBlock::thinking("secret"),
                ],
                sections: [
                    ("a".into(), Some("obsolete".into())),
                    ("b".into(), Some("removed".into())),
                ]
                .into(),
                ..Default::default()
            }),
            Message::Custom(CustomMessage {
                kind: "audit".into(),
                payload: json!({}),
                display: Some("local".into()),
            }),
            Message::user("go"),
            Message::System(SystemMessage {
                sections: [
                    ("a".into(), Some("current".into())),
                    ("b".into(), None),
                    ("tool_changes".into(), Some("added".into())),
                ]
                .into(),
                ..Default::default()
            }),
            answer,
        ],
        ..Default::default()
    };
    let payload = convert::payload(&input, "m", false).unwrap();
    assert_eq!(
        payload["messages"],
        json!([
            {"role":"system","content":"42\n\na\n\ncurrent\n\ntool_changes\n\nadded"},
            {"role":"user","content":"go"},
            {"role":"assistant","content":"result {\"ok\":true}"}
        ])
    );
}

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
    assert_eq!(
        convert::complete(&v).unwrap().usage.unwrap().total_tokens,
        7
    );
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
    stream
        .feed(b"data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
        .unwrap();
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

#[test]
fn mantle_overrides_route_both_families_on_either_client() {
    for client in [BedrockModel::mantle, BedrockModel::mantle_openai] {
        let model = client("us-east-1", "chat/openai.gpt-5.4").unwrap();
        let ep = Endpoint::parse(&model.base).unwrap();
        for (api, suffix) in [("chat", "chat/completions"), ("responses", "responses")] {
            for (id, base) in [
                ("openai.gpt-5.4", "openai/v1"),
                ("openai.gpt-oss-20b", "v1"),
                ("openai.gpt-5.4", "openai/v1"),
            ] {
                for stream in [false, true] {
                    let input = ModelRequest::default().with_model(format!("{api}/{id}"));
                    let wire = ep.request(&input, &model.model, stream).unwrap();
                    assert_eq!(
                        wire.url,
                        format!("https://bedrock-mantle.us-east-1.api.aws/{base}/{suffix}")
                    );
                    assert_eq!(wire.body["model"], id);
                }
            }
        }
    }
}

#[test]
fn invoke_requires_a_known_model_family_even_for_arns() {
    for resource in [
        "foundation-model/meta.llama3-8b-instruct-v1:0",
        "application-inference-profile/abc123",
        "application-inference-profile/anthropic.claude-3",
    ] {
        let arn = format!("arn:aws:bedrock:us-east-1:123456789012:{resource}");
        assert!(BedrockModel::runtime("us-east-1", &format!("invoke/{arn}")).is_err());
        assert!(BedrockModel::runtime("us-east-1", &format!("converse/{arn}")).is_ok());
    }
    for (resource, field) in [
        (
            "inference-profile/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            "anthropic_version",
        ),
        ("foundation-model/amazon.nova-lite-v1:0", "schemaVersion"),
    ] {
        let model = format!("invoke/arn:aws:bedrock:us-east-1:123456789012:{resource}");
        let wire = Endpoint::parse(RUNTIME)
            .unwrap()
            .prepare(json!({"model":model}))
            .unwrap();
        assert!(wire.body[field].is_string());
        assert!(wire.url.contains("%2F"));
    }
}

#[test]
fn tool_media_and_blank_results_keep_their_call_ids() {
    use tinyinference_llm::{ContentBlock, message::ImageRef};
    let ep = Endpoint::parse(RUNTIME).unwrap();
    let url = "data:image/png;base64,YWJj";
    for with_text in [true, false] {
        let mut tool = Message::tool("c", "marker");
        let Message::Tool(t) = &mut tool else {
            unreachable!()
        };
        if !with_text {
            t.content.clear();
        }
        t.content.push(ContentBlock::Image(ImageRef {
            url: url.into(),
            mime_type: Some("image/png".into()),
        }));
        let req = ModelRequest::new(vec![tool]);
        let wire = ep
            .request(&req, "responses/us.openai.gpt-5.4", true)
            .unwrap();
        let item = &wire.body["input"][0];
        assert_eq!(item["call_id"], "c");
        assert_eq!(item["output"][usize::from(with_text)]["image_url"], url);
        if with_text {
            assert_eq!(item["output"][0]["text"], "marker");
        }
    }
    for blank in ["", " \n"] {
        let wire=ep.prepare(json!({"model":"converse/us.amazon.nova-lite-v1:0","messages":[
            {"role":"assistant","content":blank,"tool_calls":[{"id":"c","function":{"name":"lookup","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"c","content":blank}
        ]})).unwrap();
        assert_eq!(
            wire.body["messages"][0]["content"],
            json!([{"toolUse":{"toolUseId":"c","name":"lookup","input":{}}}])
        );
        assert_eq!(
            wire.body["messages"][1]["content"][0]["toolResult"],
            json!({"toolUseId":"c","content":[{"text":"(no output)"}]})
        );
    }
}
