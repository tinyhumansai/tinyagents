use super::*;
use serde_json::Value;

const RUNTIME: &str = "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1";
const MANTLE: &str = "https://bedrock-mantle.us-east-1.api.aws/v1";

const CLAUDE_ROUTES: [(&str, &str); 3] = [
    (
        RUNTIME,
        "invoke/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    ),
    (
        RUNTIME,
        "messages/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
    ),
    (MANTLE, "messages/anthropic.claude-sonnet-4-5"),
];

#[test]
fn claude_thinking_requires_a_tool_free_turn() {
    use tinyinference_llm::{ToolSchema, model::ToolChoice};
    let tools = ModelRequest::new(vec![Message::user("What time is it?")])
        .with_tools(vec![ToolSchema::new(
            "clock",
            "Read time",
            json!({"type":"object"}),
        )])
        .with_max_tokens(4096);
    let thinking = tools
        .clone()
        .with_provider_option("thinking", json!({"type":"enabled","budget_tokens":1024}));
    let disabled = tools
        .clone()
        .with_provider_option("thinking", json!({"type":"disabled"}));
    let no_tools = thinking.clone().with_tool_choice(ToolChoice::None);
    let continuation = ModelRequest::new(vec![Message::tool("id", "12:00")])
        .with_provider_option("thinking", json!({"type":"adaptive"}));
    for (base, route) in CLAUDE_ROUTES {
        let ep = Endpoint::parse(base).unwrap();
        for stream in [false, true] {
            for request in [&thinking, &continuation] {
                assert!(
                    matches!(ep.request(request, route, stream), Err(Error::Unsupported(e)) if e.contains("tool"))
                );
            }
            for request in [&tools, &disabled] {
                let body = ep.request(request, route, stream).unwrap().body;
                assert_eq!(body["tools"][0]["name"], "clock");
            }
            let body = ep.request(&no_tools, route, stream).unwrap().body;
            assert!(body.get("tools").is_none());
            assert_eq!(body["thinking"]["budget_tokens"], 1024);
        }
    }
}

#[test]
fn claude_thinking_conflicts_with_typed_and_provider_sampling() {
    let thinking = ModelRequest::default()
        .with_max_tokens(4096)
        .with_provider_option("thinking", json!({"type":"enabled","budget_tokens":1024}));
    let conflicts = [
        thinking.clone().with_temperature(0.0),
        thinking.clone().with_top_p(0.5),
        thinking
            .clone()
            .with_provider_option("temperature", json!(0.0)),
        thinking.clone().with_provider_option("top_p", json!(0.5)),
        thinking.clone().with_provider_option("top_k", json!(20)),
    ];
    for (base, route) in CLAUDE_ROUTES {
        let ep = Endpoint::parse(base).unwrap();
        for stream in [false, true] {
            for request in &conflicts {
                assert!(
                    matches!(ep.request(request, route, stream), Err(Error::Validation(e)) if e.contains("thinking"))
                );
            }
            let body = ep.request(&thinking, route, stream).unwrap().body;
            assert_eq!(body["thinking"]["type"], "enabled");
            let plain = ModelRequest::default().with_temperature(0.0);
            assert_eq!(
                ep.request(&plain, route, stream).unwrap().body["temperature"],
                0.0
            );
        }
    }
}

#[test]
fn sampling_and_stop_fields_follow_the_selected_protocol() {
    for (route, nested, stop_key) in [
        ("chat/openai.gpt-oss-20b-1:0", false, "stop"),
        (
            "messages/us.anthropic.claude-3-haiku",
            false,
            "stop_sequences",
        ),
        (
            "invoke/us.anthropic.claude-3-haiku",
            false,
            "stop_sequences",
        ),
        ("invoke/us.amazon.nova-lite-v1:0", true, "stopSequences"),
        ("converse/us.amazon.nova-lite-v1:0", true, "stopSequences"),
    ] {
        let input = ModelRequest::default()
            .with_temperature(0.0)
            .with_top_p(0.1)
            .with_stop_sequences(["END"])
            .with_max_tokens(8);
        for stream in [false, true] {
            let body = Endpoint::parse(RUNTIME)
                .unwrap()
                .request(&input, route, stream)
                .unwrap()
                .body;
            let settings = if nested {
                &body["inferenceConfig"]
            } else {
                &body
            };
            assert_eq!(settings["temperature"], 0.0, "{route}");
            assert_eq!(settings[if nested { "topP" } else { "top_p" }], 0.1);
            assert_eq!(settings[stop_key], json!(["END"]));
            if nested {
                assert_eq!(settings["maxTokens"], 8);
            }
        }
    }
}

#[test]
fn responses_honors_caps_and_rejects_stop_sequences() {
    let ep = Endpoint::parse(MANTLE).unwrap();
    let route = "responses/openai.gpt-oss-20b";
    let input = ModelRequest::default()
        .with_temperature(0.0)
        .with_top_p(0.1);
    for limit in [8, 16, 127] {
        let wire = ep.request(&input.clone().with_max_tokens(limit), route, true);
        if limit < 16 {
            assert!(matches!(wire, Err(Error::Validation(e)) if e.contains("16")));
        } else {
            let body = wire.unwrap().body;
            assert_eq!(body["max_output_tokens"], limit);
            assert_eq!(body["temperature"], 0.0);
            assert_eq!(body["top_p"], 0.1);
        }
    }
    let stopped = input.with_stop_sequences(["END"]);
    assert!(matches!(
        ep.request(&stopped, route, false),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn provider_options_cannot_replace_typed_fields_or_control_dispatch() {
    let ep = Endpoint::parse(MANTLE).unwrap();
    let route = "chat/openai.gpt-oss-20b";
    let input = ModelRequest::default().with_provider_options(json!({"temperature":0.2}));
    assert_eq!(
        ep.request(&input, route, false).unwrap().body["temperature"],
        0.2
    );
    assert!(matches!(
        ep.request(&input.with_temperature(0.0), route, false),
        Err(Error::Validation(_))
    ));
    for options in [
        json!({"stream":true}),
        json!({"model":"other"}),
        json!({"max_completion_tokens":500}),
        json!({"thinking":{}}),
        json!([1]),
    ] {
        let input = ModelRequest::default().with_provider_options(options);
        assert!(ep.request(&input, route, false).is_err());
    }
}

#[test]
fn model_overrides_are_validated_before_dispatch() {
    let ep = Endpoint::parse(RUNTIME).unwrap();
    let route = "converse/us.amazon.nova-lite-v1:0";
    let input = ModelRequest::default().with_temperature(0.0);
    for stream in [false, true] {
        let opus = input
            .clone()
            .with_model("invoke/us.anthropic.claude-opus-4-7");
        assert!(matches!(
            ep.request(&opus, route, stream),
            Err(Error::Unsupported(_))
        ));
        let haiku = input
            .clone()
            .with_top_p(0.1)
            .with_model("messages/us.anthropic.claude-haiku-4-5");
        assert!(matches!(
            ep.request(&haiku, route, stream),
            Err(Error::Validation(_))
        ));
    }
}

#[test]
fn json_object_is_explicit_or_rejected_on_both_call_paths() {
    let ep = Endpoint::parse(MANTLE).unwrap();
    let input = ModelRequest::default().with_response_format(ResponseFormat::JsonObject);
    for stream in [false, true] {
        let chat = ep
            .request(&input, "chat/openai.gpt-oss-20b", stream)
            .unwrap();
        assert_eq!(chat.body["response_format"], json!({"type":"json_object"}));
        let response = ep
            .request(&input, "responses/openai.gpt-oss-20b", stream)
            .unwrap();
        assert_eq!(
            response.body["text"]["format"],
            json!({"type":"json_object"})
        );
        for route in [
            "messages/anthropic.claude-haiku-4-5",
            "chat/unknown",
            "responses/unknown",
        ] {
            assert!(matches!(
                ep.request(&input, route, stream),
                Err(Error::Unsupported(_))
            ));
        }
    }
}

#[test]
fn schema_uses_the_native_format_for_each_api() {
    let schema = json!({"type":"object","properties":{},"additionalProperties":false});
    let input = ModelRequest::default()
        .with_response_format(ResponseFormat::json_schema("result", schema.clone()));
    let ep = Endpoint::parse(RUNTIME).unwrap();
    for (route, path) in [
        (
            "chat/openai.gpt-oss-20b-1:0",
            "/response_format/json_schema/schema",
        ),
        ("responses/us.openai.gpt-5.4", "/text/format/schema"),
        (
            "invoke/us.anthropic.claude-haiku-4-5",
            "/output_config/format/schema",
        ),
        (
            "messages/us.anthropic.claude-haiku-4-5",
            "/output_config/format/schema",
        ),
        (
            "converse/us.anthropic.claude-haiku-4-5",
            "/outputConfig/textFormat/structure/jsonSchema/schema",
        ),
    ] {
        let body = ep.request(&input, route, false).unwrap().body;
        let actual = body.pointer(path).unwrap();
        if let Some(encoded) = actual.as_str() {
            assert_eq!(serde_json::from_str::<Value>(encoded).unwrap(), schema);
        } else {
            assert_eq!(actual, &schema);
        }
    }
    assert!(matches!(
        ep.request(&input, "invoke/us.amazon.nova-lite-v1:0", false),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn reasoning_effort_follows_the_effective_api() {
    use tinyinference_llm::model::ReasoningEffort;
    let ep = Endpoint::parse(MANTLE).unwrap();
    for stream in [false, true] {
        for (route, key, path) in [
            (
                "chat/openai.gpt-oss-20b",
                "reasoning_effort",
                "/reasoning_effort",
            ),
            (
                "responses/openai.gpt-oss-20b",
                "reasoning",
                "/reasoning/effort",
            ),
        ] {
            let req = ModelRequest::default()
                .with_model(route)
                .with_reasoning_effort(ReasoningEffort::High);
            let wire = ep.request(&req, "chat/unused", stream).unwrap();
            assert_eq!(wire.body.pointer(path).unwrap(), "high");
            assert!(
                ep.request(&req.with_provider_option(key, json!("low")), route, stream)
                    .is_err()
            );
            let off = ModelRequest::default().with_reasoning_effort(ReasoningEffort::None);
            assert!(ep.request(&off, route, stream).is_err());
            let hosted = route.replace("oss-20b", "5.4");
            assert_eq!(
                ep.request(&off, &hosted, stream)
                    .unwrap()
                    .body
                    .pointer(path)
                    .unwrap(),
                "none"
            );
        }
    }
}
