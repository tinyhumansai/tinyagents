use super::super::{convert, reply, types::Endpoint};
use super::*;
use tinyinference_llm::{Message, ModelRequest};

fn round_trip(route: &str, reply: Value, expected: &[Value]) {
    let ep = Endpoint::parse("https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1").unwrap();
    let wire = ep.request(&ModelRequest::default(), route, false).unwrap();
    let normalized = reply::completion(&wire, reply.to_string().as_bytes()).unwrap();
    let response = convert::complete(&normalized).unwrap();
    assert_eq!(response.text(), "");
    assert_eq!(response.tool_calls()[0].id, "call");
    let saved = serde_json::to_string(&Message::Assistant(response.message)).unwrap();
    let assistant = serde_json::from_str(&saved).unwrap();
    let history = ModelRequest::new(vec![assistant, Message::tool("call", "result")]);
    let next = ep.request(&history, route, true).unwrap();
    let items = if next.api == Api::Responses {
        assert_eq!(next.body["store"], false);
        assert_eq!(next.body["include"], json!(["reasoning.encrypted_content"]));
        assert_eq!(next.body["input"][expected.len()]["call_id"], "call");
        assert_eq!(next.body["input"][expected.len() + 1]["call_id"], "call");
        &next.body["input"]
    } else {
        assert_eq!(
            next.body["messages"][0]["content"][expected.len()]["toolUse"]["toolUseId"],
            "call"
        );
        &next.body["messages"][0]["content"]
    };
    assert_eq!(&items.as_array().unwrap()[..expected.len()], expected);
    assert!(
        ep.request(&history, "chat/openai.gpt-oss-20b-1:0", false)
            .is_err()
    );
    let other =
        Endpoint::parse("https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1").unwrap();
    assert!(other.request(&history, route, false).is_err());
    assert!(
        ep.request(&history, &format!("{route}-other"), false)
            .is_err()
    );
}

#[test]
fn signed_and_redacted_converse_blocks_survive_a_tool_turn() {
    let signed = json!({"reasoningContent":{"reasoningText":{"text":"fixture","signature":"sig"}}});
    let redacted = json!({"reasoningContent":{"redactedContent":"YWJj"}});
    let tool = json!({"toolUse":{"toolUseId":"call","name":"lookup","input":{}}});
    let raw =
        json!({"stopReason":"tool_use","output":{"message":{"content":[signed,redacted,tool]}}});
    let mut replay = Replay::default();
    for (i, piece) in [
        (0, json!({"text":"fix"})),
        (0, json!({"text":"ture"})),
        (0, json!({"signature":"sig"})),
        (1, json!({"redactedContent":"YQ=="})),
        (1, json!({"redactedContent":"YmM="})),
    ] {
        replay
            .event(
                Api::Converse,
                "contentBlockDelta",
                &json!({"contentBlockIndex":i,"delta":{"reasoningContent":piece}}),
            )
            .unwrap();
    }
    assert_eq!(replay.0[&0], signed);
    assert_eq!(replay.0[&1], redacted);
    round_trip(
        "converse/us.anthropic.claude-haiku-4-5",
        raw,
        &[signed, redacted],
    );
}

#[test]
fn stateless_responses_replays_encrypted_items_once() {
    let item = json!({"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"opaque"});
    let call = json!({"type":"function_call","id":"fc_1","call_id":"call","name":"lookup","arguments":"{}"});
    let raw = json!({"status":"completed","output":[item,call]});
    let mut replay = Replay::default();
    replay
        .event(
            Api::Responses,
            "response.output_item.added",
            &json!({"output_index":0,"item":{"type":"reasoning","id":"rs_1"}}),
        )
        .unwrap();
    replay
        .event(
            Api::Responses,
            "response.output_item.done",
            &json!({"output_index":0,"item":item}),
        )
        .unwrap();
    replay
        .event(
            Api::Responses,
            "response.completed",
            &json!({"response":raw}),
        )
        .unwrap();
    assert_eq!(replay.0.len(), 1);
    assert_eq!(replay.0[&0], item);
    round_trip("responses/us.openai.gpt-5.4", raw, &[item]);
}
