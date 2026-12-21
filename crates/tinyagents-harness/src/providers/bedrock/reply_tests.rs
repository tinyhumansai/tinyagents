use super::super::{Endpoint, StreamAccumulator, convert};
use super::*;
use std::collections::HashMap;
use tinyinference_llm::ModelResponse;

fn request(model: &str) -> Request {
    Endpoint::parse("https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1")
        .unwrap()
        .prepare(json!({"model":model}))
        .unwrap()
}

fn collect(events: Vec<Value>) -> ModelResponse {
    let mut calls = HashMap::new();
    let mut acc = StreamAccumulator::new();
    for event in events {
        for part in convert::fragments(&event, &mut calls).unwrap() {
            acc.push(&part);
        }
    }
    acc.finish().unwrap()
}

#[test]
fn regular_and_streamed_usage_keep_cache_and_reasoning_details() {
    use crate::cost::{ModelPricing, estimate_cost};
    let pricing = ModelPricing {
        input_per_token: Some(1.0),
        cache_read_input_per_token: Some(0.5),
        cache_creation_input_per_token: Some(2.0),
        ..Default::default()
    };
    for (model, mut reply, usage, expected_input) in [
        (
            "chat/openai.gpt-oss-20b-1:0",
            json!({"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}),
            json!({"prompt_tokens":100,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":60,"cache_write_tokens":9},"completion_tokens_details":{"reasoning_tokens":7}}),
            100,
        ),
        (
            "responses/us.openai.gpt-5.4",
            json!({"status":"completed","output":[]}),
            json!({"input_tokens":100,"output_tokens":20,"input_tokens_details":{"cached_tokens":60,"cache_write_tokens":9},"output_tokens_details":{"reasoning_tokens":7}}),
            100,
        ),
        (
            "messages/us.anthropic.claude-haiku-4-5",
            json!({"stop_reason":"end_turn","content":[]}),
            json!({"input_tokens":100,"output_tokens":20,"cache_read_input_tokens":60,"cache_creation_input_tokens":9,"reasoning_tokens":7}),
            169,
        ),
        (
            "converse/us.amazon.nova-lite-v1:0",
            json!({"stopReason":"end_turn","output":{"message":{"content":[]}}}),
            json!({"inputTokens":100,"outputTokens":20,"cacheReadInputTokens":60,"cacheWriteInputTokens":9,"reasoningTokens":7}),
            169,
        ),
    ] {
        let req = request(model);
        reply["usage"] = usage.clone();
        let data = completion(&req, reply.to_string().as_bytes()).unwrap();
        let counts = convert::complete(&data).unwrap().usage.unwrap();
        assert_eq!(counts.input_tokens, expected_input, "{model}");
        assert_eq!(counts.total_tokens, expected_input + 20, "{model}");
        assert_eq!(counts.cache_read_tokens, 60);
        assert_eq!(counts.cache_creation_tokens, 9);
        assert_eq!(counts.reasoning_tokens, 7);
        let cost = estimate_cost(&pricing, &counts);
        // Chat and Responses include both cache counts in their 100 tokens.
        // Native services report 100 uncached tokens plus the two counts.
        let uncached = if expected_input == 100 { 31.0 } else { 100.0 };
        assert_eq!(cost.input_cost, uncached, "{model}");
        assert_eq!(cost.cache_cost, 48.0, "{model}");

        let mut stream = Stream::new(&req);
        let mut events = Vec::new();
        match req.api {
            Api::Chat => {
                stream
                    .event(
                        "",
                        &json!({"choices":[{"finish_reason":"stop"}]}),
                        &mut events,
                    )
                    .unwrap();
                stream
                    .event("", &json!({"usage":usage}), &mut events)
                    .unwrap();
                stream.feed(b"data: [DONE]\n\n").unwrap();
            }
            Api::Responses => stream
                .event(
                    "response.completed",
                    &json!({"response":reply}),
                    &mut events,
                )
                .unwrap(),
            Api::Messages => {
                stream
                    .event(
                        "message_start",
                        &json!({"message":{"usage":usage}}),
                        &mut events,
                    )
                    .unwrap();
                stream
                    .event(
                        "message_delta",
                        &json!({"delta":{"stop_reason":"end_turn"}}),
                        &mut events,
                    )
                    .unwrap();
                stream
                    .event("message_stop", &json!({}), &mut events)
                    .unwrap();
            }
            Api::Converse => {
                stream
                    .event(
                        "messageStop",
                        &json!({"stopReason":"end_turn"}),
                        &mut events,
                    )
                    .unwrap();
                stream
                    .event("metadata", &json!({"usage":usage}), &mut events)
                    .unwrap();
            }
            Api::Invoke => unreachable!(),
        }
        events.extend(stream.end().unwrap());
        assert_eq!(collect(events).usage, Some(counts), "{model}");
    }
}

#[test]
fn converse_cache_reads_do_not_discount_uncached_input() {
    use crate::cost::{ModelPricing, estimate_cost};
    let req = request("converse/us.amazon.nova-lite-v1:0");
    let reply = json!({
        "stopReason":"end_turn","output":{"message":{"content":[{"text":"ok"}]}},
        "usage":{"inputTokens":100,"cacheReadInputTokens":60,"outputTokens":20}
    });
    let data = completion(&req, reply.to_string().as_bytes()).unwrap();
    let usage = convert::complete(&data).unwrap().usage.unwrap();
    assert_eq!(usage.input_tokens, 160);
    assert_eq!(usage.total_tokens, 180);
    let pricing = ModelPricing {
        input_per_token: Some(1.0),
        cache_read_input_per_token: Some(0.5),
        ..Default::default()
    };
    let cost = estimate_cost(&pricing, &usage);
    assert_eq!(cost.input_cost, 100.0);
    assert_eq!(cost.cache_cost, 30.0);
}

#[test]
fn tool_arguments_default_only_when_an_empty_block_closes() {
    let mut stream = Stream::new(&request("messages/us.anthropic.claude-haiku-4-5"));
    let mut events = vec![];
    for (index, id, pieces) in [
        (1, "none", vec![]),
        (3, "empty", vec![""]),
        (4, "split", vec!["", "{\"n\":", "123}"]),
    ] {
        let start = json!({"index":index,"content_block":{"type":"tool_use","id":id,"name":"run","input":{}}});
        stream
            .event("content_block_start", &start, &mut events)
            .unwrap();
        assert!(events.is_empty());
        for piece in pieces {
            let delta = json!({"index":index, "delta":{"partial_json":piece}});
            stream
                .event("content_block_delta", &delta, &mut events)
                .unwrap();
        }
        stream
            .event("content_block_stop", &json!({"index":index}), &mut events)
            .unwrap();
    }
    assert!(events.is_empty());
    stream
        .event(
            "message_delta",
            &json!({"delta":{"stop_reason":"tool_use"}}),
            &mut events,
        )
        .unwrap();
    stream
        .event("message_stop", &json!({}), &mut events)
        .unwrap();
    events.extend(stream.end().unwrap());
    let response = collect(events);
    let calls = response.tool_calls();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0].arguments, json!({}));
    assert_eq!(calls[1].arguments, json!({}));
    assert_eq!(calls[2].arguments, json!({"n":123}));
}

#[test]
fn converse_requires_a_stop_followed_by_usage_metadata() {
    let req = request("converse/us.amazon.nova-lite-v1:0");
    let mut stream = Stream::new(&req);
    let mut events = vec![];
    let metadata = json!({"usage":{"inputTokens":5,"outputTokens":2}});
    let stop = json!({"stopReason":"end_turn"});
    stream.event("metadata", &metadata, &mut events).unwrap();
    assert!(stream.end().is_err());
    stream.event("messageStop", &stop, &mut events).unwrap();
    assert!(stream.end().unwrap_err().contains("metadata"));
    stream.event("metadata", &metadata, &mut events).unwrap();
    let done = stream.end().unwrap();
    assert_eq!(done[0]["choices"][0]["finish_reason"], "stop");
    assert_eq!(collect(done).usage.unwrap().total_tokens, 7);
}

#[test]
fn malformed_converse_output_never_completes_successfully() {
    let req = request("converse/us.amazon.nova-lite-v1:0");
    for reason in ["malformed_model_output", "malformed_tool_use"] {
        let block = json!({"toolUse":{"toolUseId":"c","name":"run","input":{}}});
        let raw = json!({"stopReason":reason,"output":{"message":{"content":[block]}}});
        assert!(
            completion(&req, raw.to_string().as_bytes())
                .unwrap_err()
                .contains(reason)
        );
        let mut stream = Stream::new(&req);
        let mut events = vec![];
        stream
            .event("messageStop", &json!({"stopReason":reason}), &mut events)
            .unwrap();
        stream
            .event("metadata", &json!({"usage":{"inputTokens":1}}), &mut events)
            .unwrap();
        assert!(stream.end().unwrap_err().contains(reason));
    }
    assert_eq!(finish("tool_use", true).unwrap(), "tool_calls");
    assert_eq!(finish("end_turn", false).unwrap(), "stop");
}

#[test]
fn sse_limit_applies_before_buffering_each_line() {
    let req = request("chat/openai.gpt-oss-20b");
    let mut stream = Stream::new(&req);
    assert!(stream.feed(&vec![b'x'; MAX_SSE_LINE + 1]).is_err());
    assert_eq!(stream.pending.capacity(), 0);
    stream.feed(&vec![b'x'; MAX_SSE_LINE]).unwrap();
    assert!(stream.feed(b"x\n").is_err());
    assert_eq!(stream.pending.len(), MAX_SSE_LINE);
    let mut stream = Stream::new(&req);
    let lines = format!(":{}\n", "x".repeat(MAX_SSE_LINE / 2)).repeat(3);
    assert!(stream.feed(lines.as_bytes()).is_ok());
    assert!(stream.pending.is_empty());
}

#[test]
fn flush_ambiguous_prefixes_but_never_unclosed_reasoning() {
    let req = request("chat/openai.gpt-oss-20b-1:0");
    for (text, expected) in [
        ("<", "<"),
        (" <reas", " <reas"),
        ("<reasoning>", ""),
        ("<reasoning>private", ""),
    ] {
        let raw = json!({"choices":[{"message":{"content":text},"finish_reason":"stop"}]});
        let regular = completion(&req, raw.to_string().as_bytes()).unwrap();
        assert_eq!(convert::complete(&regular).unwrap().text(), expected);
        let mut stream = Stream::new(&req);
        let event = json!({"choices":[{"delta":{"content":text},"finish_reason":"stop"}]});
        let mut events = stream
            .feed(format!("data: {event}\n\ndata: [DONE]\n\n").as_bytes())
            .unwrap();
        events.extend(stream.end().unwrap());
        assert_eq!(collect(events).text(), expected);
    }
}
