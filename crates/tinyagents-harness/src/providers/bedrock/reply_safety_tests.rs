use super::super::convert;
use super::*;
use tinyinference_llm::{Message, ModelResponse};

fn request(model: &str) -> Request {
    super::super::Endpoint::parse("https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1")
        .unwrap()
        .prepare(json!({"model":model}))
        .unwrap()
}

fn converse_call(id: &str) -> Value {
    json!({"toolUse":{"toolUseId":id,"name":"lookup","input":{}}})
}

fn decode(stop: &str, parts: Value) -> Result<ModelResponse, String> {
    let raw = json!({"output":{"message":{"content":parts}},"stopReason":stop});
    let data = completion(
        &request("converse/us.amazon.nova-lite-v1:0"),
        raw.to_string().as_bytes(),
    )?;
    convert::complete(&data).map_err(|e| e.to_string())
}

#[tokio::test]
async fn only_valid_batches_reach_the_registered_tool() {
    use crate::testkit::{FakeTool, ScriptedModel, text_response};
    use std::sync::Arc;
    let a = converse_call("a");
    let b = converse_call("b");
    let mut cases = vec![
        ("tool_use", json!([a, a]), 0),
        (
            "tool_use",
            json!([a,{"toolUse":{"toolUseId":"b","name":"lookup","input":[]}}]),
            0,
        ),
        ("tool_use", json!([a, b]), 2),
    ];
    for stop in [
        "guardrail_intervened",
        "content_filtered",
        "refusal",
        "unknown",
        "model_context_window_exceeded",
        "max_tokens",
        "end_turn",
    ] {
        cases.push((stop, json!([a, b]), 0));
    }
    for (stop, parts, expected) in cases {
        let tool = Arc::new(FakeTool::returning("lookup", "ok"));
        let decoded = decode(stop, parts);
        assert_eq!(decoded.is_ok(), expected > 0, "{stop}");
        if let Ok(response) = decoded {
            let mut harness: crate::runtime::AgentHarness<()> = crate::runtime::AgentHarness::new();
            harness
                .with_model_resolver(Arc::new(crate::host::FixedModelResolver::named(
                    "mock",
                    Arc::new(ScriptedModel::new(vec![response, text_response("ok")])) as _,
                )))
                .register_tool(tool.clone() as _);
            harness
                .invoke_default(&(), vec![Message::user("lookup")])
                .await
                .unwrap();
        }
        assert_eq!(tool.calls().len(), expected);
    }
}

fn start(i: u64, id: &str) -> Value {
    json!({"contentBlockIndex":i,"start":{"toolUse":{"toolUseId":id,"name":"lookup"}}})
}

fn batch(stop: &str, second: &str, argument: Value) -> Result<Vec<Value>, String> {
    let mut s = Stream::new(&request("converse/us.amazon.nova-lite-v1:0"));
    let mut events = vec![];
    for (k, e) in [
        ("contentBlockStart", start(0, "a")),
        ("contentBlockStart", start(1, second)),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex":0,"delta":{"toolUse":{"input":"{\"n\":"}}}),
        ),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex":1,"delta":{"toolUse":{"input":argument}}}),
        ),
        ("contentBlockStop", json!({"contentBlockIndex":1})),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex":0,"delta":{"toolUse":{"input":"1}"}}}),
        ),
        ("contentBlockStop", json!({"contentBlockIndex":0})),
        ("messageStop", json!({"stopReason":stop})),
        ("metadata", json!({"usage":{"inputTokens":4}})),
    ] {
        s.event(k, &e, &mut events)?;
        assert!(events.is_empty(), "released calls before final validation");
    }
    s.end()
}

#[test]
fn interleaved_tools_require_valid_ids_arguments_and_outcome() {
    let events = batch("tool_use", "b", json!("{}")).unwrap();
    let calls = &events[0]["choices"][0]["delta"]["tool_calls"];
    assert_eq!(calls[0]["id"], "a");
    assert_eq!(calls[1]["id"], "b");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"n":1}"#);
    for reason in [
        "max_tokens",
        "content_filtered",
        "guardrail_intervened",
        "unknown",
        "refusal",
        "malformed_tool_use",
    ] {
        assert!(batch(reason, "b", json!("{}")).is_err());
    }
    assert!(batch("tool_use", "a", json!("{}")).is_err());
    for arg in [json!(42), json!("{"), json!("[]"), json!("null")] {
        assert!(batch("tool_use", "b", arg).is_err());
    }
    let mut s = Stream::new(&request("converse/us.amazon.nova-lite-v1:0"));
    let mut out = vec![];
    s.event("contentBlockStart", &start(0, "a"), &mut out)
        .unwrap();
    s.event(
        "contentBlockStop",
        &json!({"contentBlockIndex":0}),
        &mut out,
    )
    .unwrap();
    assert!(
        s.event("contentBlockStart", &start(0, "b"), &mut out)
            .is_err()
    );
    assert!(out.is_empty());
}

#[test]
fn input_can_arrive_only_at_start_or_completion() {
    let mut s = Stream::new(&request("messages/anthropic.claude-3-haiku"));
    let mut out = vec![];
    s.event("content_block_start",&json!({"index":0,"content_block":{"type":"tool_use","id":"a","name":"lookup","input":{"n":1}}}),&mut out).unwrap();
    s.event("content_block_stop", &json!({"index":0}), &mut out)
        .unwrap();
    s.event(
        "message_delta",
        &json!({"delta":{"stop_reason":"tool_use"}}),
        &mut out,
    )
    .unwrap();
    s.event("message_stop", &json!({}), &mut out).unwrap();
    assert!(out.is_empty());
    assert_eq!(
        s.end().unwrap()[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
        r#"{"n":1}"#
    );
    let req = request("responses/us.openai.gpt-5.4");
    for args in [json!(42), json!("null"), json!("{"), json!(r#"{"n":1}"#)] {
        let item = json!({"type":"function_call","call_id":"a","name":"lookup","arguments":args});
        let reply = json!({"status":"completed","output":[item]});
        let ok = args == r#"{"n":1}"#;
        assert_eq!(completion(&req, reply.to_string().as_bytes()).is_ok(), ok);
        let mut stream = Stream::new(&req);
        stream.event("response.output_item.added",&json!({"output_index":0,"item":{"type":"function_call","call_id":"a","name":"lookup","arguments":""}}),&mut out).unwrap();
        let result = stream
            .event("response.completed", &json!({"response":reply}), &mut out)
            .and_then(|_| stream.end());
        assert_eq!(result.is_ok(), ok);
        if ok {
            assert_eq!(
                result.unwrap()[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
                args
            );
        }
    }
}

#[test]
fn corrupt_text_is_not_a_successful_partial_answer() {
    assert!(decode("end_turn", json!([{"text":"A"},{"text":42},{"text":"B"}])).is_err());
    let mut s = Stream::new(&request("converse/us.amazon.nova-lite-v1:0"));
    let mut events = vec![];
    s.event(
        "contentBlockDelta",
        &json!({"delta":{"text":"A"}}),
        &mut events,
    )
    .unwrap();
    assert!(
        s.event(
            "contentBlockDelta",
            &json!({"delta":{"text":42}}),
            &mut events
        )
        .is_err()
    );
}

#[test]
fn chat_requires_both_terminals_and_multiline_sse_survives_split_utf8() {
    let req = request("chat/openai.gpt-oss-20b-1:0");
    let stop = "data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n";
    let done = "data: [DONE]\n\n";
    for only in [stop, done] {
        let mut s = Stream::new(&req);
        s.feed(only.as_bytes()).unwrap();
        assert!(s.end().is_err());
    }
    for name in [
        "messages/anthropic.claude-3-haiku",
        "responses/us.openai.gpt-5.4",
    ] {
        let mut s = Stream::new(&request(name));
        s.feed(done.as_bytes()).unwrap();
        assert!(s.end().is_err());
    }
    let mut s = Stream::new(&req);
    let wire = format!(
        "data: {{\"choices\":\r\ndata: [{{\"delta\":{{\"content\":\"你好\"}}}}]}}\r\n\r\n{stop}{done}"
    );
    let out: Vec<_> = wire.bytes().flat_map(|b| s.feed(&[b]).unwrap()).collect();
    assert_eq!(out[0]["choices"][0]["delta"]["content"], "你好");
    s.end().unwrap();
    let mut s = Stream::new(&req);
    let line = format!("data: {}\n", "x".repeat(MAX_SSE_LINE / 2));
    s.feed(line.as_bytes()).unwrap();
    assert!(s.feed(line.as_bytes()).is_err());
}

#[test]
fn only_leading_reasoning_blocks_are_private() {
    let req = request("chat/openai.gpt-oss-20b-1:0");
    let content =
        "<reasoning>A</reasoning> \n<reasoning>B</reasoning>OK <reasoning>literal</reasoning>";
    let expected = "OK <reasoning>literal</reasoning>";
    let raw = json!({"choices":[{"message":{"content":content},"finish_reason":"stop"}]});
    let regular = completion(&req, raw.to_string().as_bytes()).unwrap();
    assert_eq!(regular["choices"][0]["message"]["content"], expected);
    for split in 0..content.len() {
        let mut s = Stream::new(&req);
        let mut out = vec![];
        for piece in [&content[..split], &content[split..]] {
            s.event(
                "",
                &json!({"choices":[{"delta":{"content":piece}}]}),
                &mut out,
            )
            .unwrap();
        }
        let answer: String = out
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert_eq!(answer, expected, "split {split}");
    }
}

#[test]
fn only_mantle_oss_accepts_usage_after_finish_in_place_of_done() {
    let ep = super::super::Endpoint::parse("https://bedrock-mantle.us-east-1.api.aws/v1").unwrap();
    let oss = ep
        .prepare(json!({"model":"chat/openai.gpt-oss-20b","stream":true}))
        .unwrap();
    let hosted = ep
        .prepare(json!({"model":"chat/openai.gpt-5.4","stream":true}))
        .unwrap();
    let runtime = request("chat/openai.gpt-oss-20b-1:0");
    let stop = "data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n";
    let usage =
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":1}}\n\n";
    for (wire, body, ok) in [
        (&oss, format!("{stop}{usage}"), true),
        (&oss, format!("{usage}{stop}"), false),
        (&oss, stop.into(), false),
        (&oss, usage.into(), false),
        (&hosted, format!("{stop}{usage}"), false),
        (&runtime, format!("{stop}{usage}"), false),
    ] {
        let mut stream = Stream::new(wire);
        stream.feed(body.as_bytes()).unwrap();
        let result = stream.end();
        assert_eq!(result.is_ok(), ok);
        if ok {
            assert_eq!(result.unwrap()[0]["usage"]["prompt_tokens"], 4);
        }
    }
}
