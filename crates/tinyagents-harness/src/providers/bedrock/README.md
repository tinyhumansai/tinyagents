# Amazon Bedrock

Enable the optional `bedrock` feature on `tinyagents-harness`. Construct a
`BedrockModel` and pass it wherever the harness takes a `ChatModel<State>`.

```rust
use tinyagents_harness::BedrockModel;
use tinyagents_harness::tinyinference_llm::{ChatModel, Message, ModelRequest};
use tinyagents_harness::tinyinference_llm::model::collect_model_stream;

async fn ask() -> tinyagents_harness::tinyinference_llm::Result<String> {
    let model = BedrockModel::runtime("us-east-1", "converse/us.amazon.nova-lite-v1:0")?;
    let request = ModelRequest {
        messages: vec![Message::user("Give me one word for a quiet lake.")],
        max_tokens: Some(128),
        ..Default::default()
    };
    let stream = model.stream(&(), request).await?;
    Ok(collect_model_stream(stream).await?.text())
}
```

Use `model.invoke(&(), request).await?` for an ordinary reply.

## Select credentials and model

Export `AWS_BEARER_TOKEN_BEDROCK` for API-key access. Unset it for AWS
credentials signed with SigV4. A local profile selected with `AWS_PROFILE`,
environment credentials including `AWS_SESSION_TOKEN`, and IAM roles are
resolved by the AWS SDK. Use `.with_api_key(Some(key))` to supply a key to
one model instance, or `.with_api_key(None)` to select IAM explicitly.

Choose `BedrockModel::runtime(region, model)` or
`BedrockModel::mantle(region, model)`. To select the `/openai/v1` route
explicitly, use `BedrockModel::mantle_openai`.
The first slash separates the API from the model ID or profile ARN.
The examples below use `us-east-1`.

| Service | API | Model field |
| --- | --- | --- |
| Runtime | InvokeModel or InvokeModelWithResponseStream | `invoke/us.anthropic.claude-haiku-4-5-20251001-v1:0` |
| Runtime | Converse or ConverseStream | `converse/us.amazon.nova-lite-v1:0` |
| Runtime | Chat Completions | `chat/openai.gpt-oss-20b-1:0` |
| Runtime | Responses | `responses/us.openai.gpt-5.4` |
| Runtime | Messages | `messages/us.anthropic.claude-haiku-4-5-20251001-v1:0` |
| Mantle | Chat Completions | `chat/openai.gpt-oss-20b` |
| Mantle | Responses | `responses/openai.gpt-oss-20b` |
| Mantle | Messages | `messages/anthropic.claude-haiku-4-5` |

For image input on Chat Completions or Responses, try `us.openai.gpt-5.4` on Runtime or `openai.gpt-5.4` on Mantle. Keep the API prefix in the model field. Mantle automatically uses `/openai/v1` for hosted GPT-5 and GPT-6 models. GPT-OSS uses `/v1` on Mantle and accepts text only.

On either Mantle constructor, each model override selects the path again.
Invoke requires a recognizable Claude or Nova model ID, foundation model
ARN or system profile ARN. Choose Converse for opaque profiles and other
supported Runtime model families. The model itself must support any tools
and image input you use. Supply images as inline base64 data URIs.
Responses uses `store=false` and the caller supplies conversation history.
Keep the full assistant message in history. The adapter stores signed
and redacted Converse blocks and Responses reasoning items in a private
`ProviderExtension` with their original positions. Treat stored history
as sensitive. GPT-5 and GPT-6 Responses requests ask for encrypted reasoning.
Replaying this state on a different model, region, service or API fails
before dispatch. Start a new conversation when switching these targets.
Responses tool output preserves inline images in ordered content arrays.
Converse omits blank assistant text and sends `(no output)` for a blank tool result.
An opaque application inference profile defaults to text input. If it points
to a vision model, use `BedrockModel::runtime(region, profile)?.with_image_input(true)`
so the harness retains image blocks during handoff.

## Generation settings

The adapter checks the effective model, including a per-call override, before
signing a regular or streamed request. It preserves explicit temperatures
(including zero), `top_p` and stop sequences in the selected protocol.
Responses rejects stop sequences and output caps below 16. The adapter never
increases a caller's token limit. Only Chat accepts a seed.

Use `with_reasoning_effort` for Chat and Responses. GPT-OSS accepts low,
medium and high. Responses also accepts a typed reasoning summary.
Claude Messages and Invoke accept a standalone thinking budget or disabled
reasoning. Unsupported requests and duplicate raw options fail locally.

For JSON object mode use GPT-OSS Chat, GPT-OSS Responses on Mantle, or GPT-5.4
Responses. Named JSON schemas use the same routes, GPT-OSS Converse, or
Claude 4.5–4.7 through Messages, Invoke or Converse. The adapter rejects
other format and model combinations, including opaque identifiers. A direct
`Auto` request uses the schema path. The harness can choose a tool fallback
before calling the model.

`provider_options` accepts an object of wire fields. A duplicate of a typed
setting is an error. Unknown keys and overrides of request routing, history,
streaming and token limits are rejected.

| API | Accepted options |
| --- | --- |
| Chat | `temperature`, `top_p`, `stop`, `seed`, `reasoning_effort` |
| Responses | `temperature`, `top_p`, `reasoning` |
| Messages and Claude Invoke | `temperature`, `top_p`, `top_k`, `stop_sequences`, `thinking` |
| Converse and Nova Invoke | Use typed settings only |

For Claude Messages and Invoke, omit `temperature`, `top_p` and `top_k`
when using extended thinking. The adapter cannot replay the original
signed thinking blocks Claude requires for tool results. Disable thinking
for tool calls and continuations. These checks run before signing and
apply to both regular and streamed requests.

## Request lifecycle

- `convert.rs` replays named system sections, including replacements and
  removals, into one prompt. JSON blocks become text. Host records stay
  local. `replay.rs` keeps reasoning separate from visible text and
  restores it on compatible requests. User and tool images must be inline.
- `request.rs` selects a regional endpoint and translates the request.
  `sign.rs` signs the final body or supplies the API key. Neither key
  nor AWS credentials are serialized into a model request.
- `reply.rs` decodes AWS frames and multiline SSE incrementally. Text
  streams immediately. GPT-OSS leading reasoning blocks stay private.
  Each SSE line and event is limited to 1 MiB. Chat requires a finish
  reason and `[DONE]`. Mantle GPT-OSS can also end with a complete
  usage-only chunk after the finish reason and clean EOF.
  Messages requires a reason and `message_stop`.
  ConverseStream requires a stop followed by usage metadata.
- `calls.rs` buffers tool input by block index. The adapter emits one
  complete `ToolCallDelta` per call in index order after validating the
  whole batch and terminal outcome. Duplicate IDs, malformed arguments,
  filtering, intervention or a truncated batch fail the turn before
  execution. Tool permissions and schema checks remain with the harness.
- Usage includes cache reads and writes in the input total exactly once.
  For example, 100 uncached input tokens, 60 cache reads, 9 cache writes
  and 20 output tokens give 169 input tokens and 189 total tokens. The
  100 uncached tokens use the standard input rate. The 9 writes also use
  that rate when the catalog omits a cache-write price.

## Verification

Run `cargo test -p tinyagents-harness --features bedrock --lib providers::bedrock`
offline. The integration suite requires both `TINYAGENTS_LIVE=1` and
`--ignored` for the following billable request.

```sh
TINYAGENTS_LIVE=1 AWS_REGION=us-east-1 BEDROCK_TEST_SURFACE=runtime-converse \
  BEDROCK_TEST_MODEL=us.amazon.nova-lite-v1:0 BEDROCK_TEST_STREAM=1 \
  cargo test -p tinyagents-integration-tests --features bedrock --test live_bedrock -- --ignored
```

Set `BEDROCK_TEST_STREAM=0` for a regular reply. For synthetic tool or
picture checks use `BEDROCK_TEST_MODE=tool` or `BEDROCK_TEST_MODE=image`.
Use a supported model and keep real credentials outside config files.
For a two-request continuation set `BEDROCK_TEST_MODE=tool-result` for
a marker or `tool-image` for a color check with a vision model. These
checks use the returned call ID and a synthetic tool result.
