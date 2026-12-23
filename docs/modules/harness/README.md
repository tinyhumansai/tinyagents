# Harness Module Specification

The optional [Bedrock provider](../../../crates/tinyagents-harness/src/providers/bedrock/README.md)
implements `ChatModel<State>`. It checks the process network policy and charges
the physical request through the harness budget hook. The same stream
accumulator folds text and indexed tool arguments into the final response.
Bedrock streams text immediately and releases complete tool deltas only
after checking the terminal outcome, IDs and JSON objects for every call.
An interrupted tool batch fails as a unit, including earlier complete calls.
Mantle GPT-OSS Chat can end with usage after a finish reason. A transport
terminator alone never completes a Chat reply.
On Mantle, the model ID selects the Chat Completions and Responses path
before the client signs or authenticates the request.
Per-call overrides select the Mantle path on either constructor.
Use Converse for opaque profile ARNs. Invoke requires a known Claude or
Nova family. Responses preserves tool images and Converse supplies a
nonblank placeholder for empty tool results.
Bedrock replays system patches before dispatch. For an opaque vision profile
ARN, call `with_image_input(true)` to preserve inline images during handoff.
Both call paths validate [generation settings](../../../crates/tinyagents-harness/src/providers/bedrock/README.md#generation-settings)
before signing. Unsupported output modes and conflicting provider options
fail locally without consuming a physical attempt.
Chat and Responses translate the harness reasoning effort for each request.
Claude Messages and Invoke reject active thinking when the request offers
tools, returns tool results or sets sampling controls.
Preserve complete assistant messages when saving history. Bedrock keeps
signed Converse blocks and stateless Responses reasoning in provider
extensions scoped to the original model, regional service and operation.
Regular replies and stream completions report the full prompt size. The
adapter adds separate cache reads and writes to native input counts and
keeps the inclusive input counts from Chat and Responses. Cache and
reasoning details remain available for pricing.

Hosts that expose a conversation-level reasoning choice can keep it in a
caller-owned `ThreadReasoningStore`, keyed by `ThreadId`. At the beginning of a
turn, call `reasoning_for_turn` once and place the returned config in that
turn's `RunPolicy::default_reasoning`. This snapshots the preference for the
turn; later changes apply to the next turn, and request-level reasoning still
wins. The host remains responsible for deciding which invocations consume the
snapshot, such as applying it only to root turns. The store is instance-scoped:
cloned handles share it, while separate stores do not. The interactive
`AGENT_TURN_MAX_OUTPUT_TOKENS` constant is available to hosts that explicitly
want output-room budgeting; it does not change `RunPolicy` defaults.

The harness is the orchestration layer around LLM calls. It owns model
registration, tool registration, prompt assembly, middleware, event streaming,
tracing, retries, limits, summarization, caching, usage accounting,
pricing, sub-agent/orchestrator steering, and test support.

The harness is currently used in two modes:

1. direct model invocation
2. model plus tools agent loop

The graph runtime formerly provided a third mode, but was removed in TinyAgents
#61. The harness now owns the direct model-tool-model loop and has no graph
runtime dependency.

## Source Inspiration

Primary references:

- <https://docs.langchain.com/oss/python/langchain/agents>
- <https://docs.langchain.com/oss/python/langchain/models>
- <https://docs.langchain.com/oss/python/langchain/tools>
- <https://docs.langchain.com/oss/python/langchain/runtime>
- <https://docs.langchain.com/oss/python/langchain/short-term-memory>
- <https://docs.langchain.com/oss/python/langchain/structured-output>
- <https://docs.langchain.com/oss/python/langchain/middleware/built-in>
- <https://docs.langchain.com/oss/python/langchain/streaming>
- <https://docs.langchain.com/oss/python/langchain/observability>
- <https://docs.langchain.com/oss/python/langchain/test>
- LangChain callback usage tracking code:
  <https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/callbacks/usage.py>
- LangChain store and chat history code:
  <https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/stores.py>
  and
  <https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/chat_history.py>
- LangChain v1 agent factory:
  <https://github.com/langchain-ai/langchain/blob/master/libs/langchain_v1/langchain/agents/factory.py>
- LangChain v1 agent middleware types and built-ins:
  <https://github.com/langchain-ai/langchain/tree/master/libs/langchain_v1/langchain/agents/middleware>
- LangChain structured output strategies:
  <https://github.com/langchain-ai/langchain/blob/master/libs/langchain_v1/langchain/agents/structured_output.py>
- LangChain model profiles:
  <https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/language_models/model_profile.py>
  and
  <https://github.com/langchain-ai/langchain/tree/master/libs/model-profiles>
- LangChain message and content-block model:
  <https://github.com/langchain-ai/langchain/tree/master/libs/core/langchain_core/messages>
- LangChain embeddings, vector stores, retrievers, and indexing:
  <https://github.com/langchain-ai/langchain/tree/master/libs/core/langchain_core/embeddings>
  <https://github.com/langchain-ai/langchain/tree/master/libs/core/langchain_core/vectorstores>
  <https://github.com/langchain-ai/langchain/blob/master/libs/core/langchain_core/retrievers.py>
  <https://github.com/langchain-ai/langchain/tree/master/libs/core/langchain_core/indexing>
- LangChain runnable config, fallbacks, retry, and event streams:
  <https://github.com/langchain-ai/langchain/tree/master/libs/core/langchain_core/runnables>
- OpenHuman PR #4261 agent graph implementation:
  <https://github.com/tinyhumansai/openhuman/pull/4261>
- OpenHuman PR #4261 state graph files:
  `src/openhuman/agent_graph/graph/`, `checkpoint/`, `hitl/`,
  `observability/`, `definitions/`, `blueprint/`, `live/`, `ops.rs`, and
  `schemas.rs`
- LangChain callbacks, tracers, and usage accounting:
  <https://github.com/langchain-ai/langchain/tree/master/libs/core/langchain_core/callbacks>
  and
  <https://github.com/langchain-ai/langchain/tree/master/libs/core/langchain_core/tracers>
- LangChain standard integration tests:
  <https://github.com/langchain-ai/langchain/tree/master/libs/standard-tests>

LangChain separates durable core primitives (`libs/core`), the v1 agent facade
(`libs/langchain_v1`), legacy/classic integrations (`libs/langchain`), partner
providers (`libs/partners`), model capability data (`libs/model-profiles`), and
standard provider test suites (`libs/standard-tests`). TinyAgents should keep a
similar separation of concerns even though it is a single Rust crate today:
harness traits first, feature-gated provider adapters second, and compatibility
tests for every adapter.

## Responsibilities

- Normalize user input into structured messages.
- Build model requests from messages, prompts, tools, host-provided context, and config.
- Track context-window pressure and choose trimming or summarization policies.
- Preserve provider prompt/KV-cache stability by making stable prompt prefixes
  explicit and keeping volatile context out of those prefixes by default.
- Dispatch model calls through provider-neutral traits.
- Resolve each agent/model call through request overrides, reusable state,
  model hints, agent defaults, registry defaults, and fallback policy.
- Dispatch embedding calls through provider-neutral traits.
- Dispatch tool calls through a registry with schema validation.
- Expose retrievers and vector stores for retrieval-augmented context assembly.
- Run the standard model-tool-model agent loop.
- Apply middleware before and after model calls, tool calls, retries, and errors.
- Enforce model-call limits, tool-call limits, timeouts, and retry policy.
- Emit typed events for tracing, streaming, and tests.
- Expose middleware hooks for hosts to load and persist short-term thread memory when configured.
- Expose durable stores through runtime context.
- Store run data, messages, events, tool artifacts, and application records
  through pluggable backends.
- Track prompt tokens, completion tokens, cached tokens, model prices, and
  run-level cost.
- Enforce optional token budgets and dollar budgets.
- Cache reusable prompts, model responses, tool artifacts, and summaries when
  policy allows.
- Distinguish local response caching from provider prompt/KV-cache reuse and
  expose cache layout events when middleware changes model-visible prompt
  segments.
- Provide deterministic test utilities.
- Describe provider capability profiles so middleware can choose safe defaults.
- Translate between provider-native message formats and TinyAgents messages.
- Persist resolved model identity in response metadata, run status, events, and
  usage/cost rows for reuse.
- Support dynamic runtime context injection into tools and middleware without
  exposing private state to model-visible schemas.
- Support model fallback, tool retry, rate limiting, and human interruption as
  explicit policies rather than ad hoc callbacks.
- Support parent-orchestrator and human steering of sub-agents, orchestrator
  agents, and harness loops through typed commands delivered at
  safe boundaries.
- Queue host-owned payloads in steer, follow-up, and collected-context lanes
  without importing host transport or UI metadata into the harness.
- Provide a standard conformance test suite for model, tool, store, and
  middleware implementations.

## Non-Responsibilities

- It does not provide a workflow or state-graph runtime.
- It does not hide provider-specific metadata when users need it.
- It does not execute arbitrary workflow language source directly.
- It does not require every provider to support every modality or output
  strategy; capability profiles describe those differences.
- It does not make hidden network calls from tools, middleware, or stores unless
  the configured implementation does so explicitly.

## Package Shape

Each substantial harness feature gets its own module. This is not just file
organization; it is an ownership rule. If a feature will need its own traits,
errors, tests, middleware, or provider adapters, it belongs in its own submodule.

Target layout:

```text
crates/tinyagents-harness/src/
  mod.rs
  agent_loop.rs
  cache.rs
  context.rs
  cost.rs
  embeddings.rs
  events.rs
  limits.rs
  message.rs
  middleware.rs
  model.rs
  prompt.rs
  providers.rs
  retry.rs
  run_queue/
    mod.rs
    mod_tests.rs
    types.rs
  runtime.rs
  steering.rs
  summarization.rs
  structured.rs
  store.rs
  testkit.rs
  tool.rs
  usage.rs
```

The current crate already has top-level `chat.rs`, `model.rs`, and `tool.rs`.
Those can either stay as public re-exports or move under `harness/` once the API
settles.

Feature ownership:

- `agent_loop`: default model-tool-model loop.
- `cache`: prompt, provider prompt/KV-cache, response, summary, and artifact
  cache policy.
- `cancel`: cooperative `CancellationToken` observed at agent-loop checkpoints
  (before each model and tool call) and in the streaming/retry paths.
- `context`: `RunConfig`, `RunContext`, inherited metadata, runtime values.
- `cost`: model pricing, budget policy, and cost rollups.
- `embeddings`: embedding providers, vector stores, retrievers, indexing, and
  retrieval-context records.
- `events`: typed harness events, sinks, streams, redaction adapters.
- `limits`: model-call, tool-call, concurrency, timeout, and recursion policy.
- `message`: structured messages, content blocks, tool call correlation.
- `middleware`: before/after/wrap hooks and middleware stack ordering.
- `model`: provider-neutral model traits, requests, responses, streams.
- `prompt`: prompt templates, rendering, and dynamic prompt context.
- `providers`: feature-gated provider adapters.
- `retry`: retry classification, backoff, attempt accounting.
- `run_queue`: generic FIFO mechanics for steer, follow-up, and
  collected-context payloads; hosts retain ownership of payload metadata.
- `runtime`: high-level `AgentHarness` builder/facade.
- `steering`: policy-checked parent/human steering of orchestrators,
  sub-agents, and harness loops.
- Streaming is provided through the agent loop and event APIs; the former
  graph stream projection was removed in TinyAgents #61.
- `summarization`: context summaries, message compaction, summary provenance.
- `structured`: typed response formats and validation.
- `store`: persistence contracts supplied by hosts.
- `testkit`: fakes, recorders, deterministic ids, trajectory assertions.
- `tool`: tool traits, schemas, validation, execution, result formatting.
- `usage`: token accounting, cached token tracking, context-window estimates.

### Host-authorized invocations and tool timeouts

Split into a focused doc: how a host capability bundle is bound to one
invocation, and how per-tool timeouts are resolved. See
[hosting.md](hosting.md).

Continued specifications: [runtime.md](runtime.md) (tool registry, agent loop,
middleware, host-owned state, and stores), [store.md](store.md) (host persistence), and
[observability-overview.md](observability-overview.md) (structured output,
events/streaming, errors, testkit, milestones).

Feature details:

- [Context feature](context.md)
- [Model and provider feature](model.md)
- [Local models and embeddings (Ollama, LM Studio)](local-models.md)
- [Embeddings and retrieval feature](embeddings.md)
- [Media generation tools](media.md)
- [Prompt feature](prompt.md)
- [Tool feature](tool.md)
- [Tool execution context and rich returns (B1/B2)](tool-context.md)
- [Nested tool calls (C9)](nested-tool-calls.md)
- [Tool exposure, discovery, and schema budgets](tool-discovery.md)
- [Tool rules: allow / deny / hide / approval patterns](tool-rules.md)
- [Tool dialects](tool-dialect.md)
- [Middleware feature](middleware.md)
- [Repeat-progress guard](repeat-progress.md)
- [Terminal outcome and turn/message lifecycle events](terminal-outcome.md)
- [Sub-agent and orchestrator steering](subagent-steering.md)
- [Structured output feature](structured-output.md)
- [Limits, retry, fallback, and rate limiting](limits-retry.md)
- [Summarization feature](summarization.md)
- [Compaction: rules, split turns, iterative summaries, overflow recovery](compaction.md)
- [Usage feature](usage.md)
- [Cost feature](cost.md)
- [Cache feature](cache.md)
- [Streaming feature](streaming.md)
- [Store feature](store.md)
- [Observability and events](observability.md)
- [Performance and capacity testing](performance.md)
- [Testkit feature](testkit.md)
- [Host authorization and tool timeouts](hosting.md)
- [LangChain feature parity map](langchain-parity.md)
- [Design notes: harness core-type sketch](design-notes.md)

## Core Types (moved)

See [`design-notes.md`](design-notes.md) for the harness core-type sketch
(`AgentHarness`, `RunConfig`, `RunContext`) — moved out of this file to keep
it under the repo's 500-line Markdown limit.

## Messages

Messages are the harness's internal data model. Raw strings should only appear
at API boundaries.

```rust
pub enum Message {
    System(SystemMessage),
    User(UserMessage),
    Assistant(AssistantMessage),
    Tool(ToolMessage),
}

pub enum ContentBlock {
    Text(String),
    Json(serde_json::Value),
    Image(ImageRef),
    Audio(AudioRef),
    File(FileRef),
    ToolCall(ToolCallBlock),
    ToolResult(ToolResultBlock),
    Reasoning(ReasoningBlock),
    Citation(CitationBlock),
    Refusal(RefusalBlock),
    ProviderExtension(serde_json::Value),
}

pub struct AssistantMessage {
    pub id: Option<String>,
    pub content: Vec<ContentBlock>,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Option<Usage>,
    pub provider: Option<ProviderMetadata>,
}

pub struct ToolMessage {
    pub tool_call_id: String,
    pub name: String,
    pub content: Vec<ContentBlock>,
    pub is_error: bool,
}
```

Required message properties:

- stable role
- structured content blocks
- assistant tool calls
- tool call ids
- tool result correlation
- usage metadata
- provider extension escape hatch
- invalid or partially parsed tool calls for streaming/provider repair
- reasoning, citation, refusal, and safety blocks when providers expose them
- provider response ids for continuation/resume APIs

The first public API can keep `ChatMessage` as a simple compatibility type, but
the harness internals should move toward richer messages before provider
integrations are added.

Provider adapters are responsible for converting between provider payloads and
this model. The conversion must be round-trip safe for supported fields and must
preserve unknown provider fields in `ProviderExtension` rather than dropping
them. Streaming adapters must merge message chunks deterministically.

## Model Registry

The model registry maps names to provider-neutral implementations.

```rust
pub struct ModelRegistry<State, Ctx = ()> {
    models: HashMap<ModelName, Arc<dyn ChatModel<State, Ctx>>>,
    default: Option<ModelName>,
}

#[async_trait]
pub trait ChatModel<State, Ctx = ()>: Send + Sync {
    async fn invoke(
        &self,
        state: &State,
        ctx: &mut RunContext<Ctx>,
        request: ModelRequest,
    ) -> Result<ModelResponse>;

    async fn stream(
        &self,
        state: &State,
        ctx: &mut RunContext<Ctx>,
        request: ModelRequest,
    ) -> Result<ModelStream>;
}
```

`ModelRequest` should contain:

- model id or registry alias
- model hints and capability requirements for smart resolution
- previous resolved-model reuse policy
- messages
- tool declarations
- tool choice policy
- response format
- temperature
- max tokens
- stop sequences
- timeout
- retry policy
- tags and metadata
- provider options
- capability requirements such as `requires_tool_calling`,
  `requires_structured_output`, `requires_image_input`, or
  `requires_tool_call_streaming`
- cache policy
- rate-limit policy
- continuation or previous-response id where a provider supports it

`ModelResponse` should contain:

- resolved model identity
- assistant message
- usage
- finish reason
- raw provider metadata
- structured response when requested
- provider response id
- safety/refusal metadata
- retry and cache metadata
- elapsed time and timing breakdown

Provider integrations should be optional features:

- `provider-openai`
- `provider-anthropic`
- `provider-ollama`
- `provider-mock`

Every provider adapter must expose a `ModelProfile`. Middleware and builders
should use profiles to reject impossible requests early, choose provider-native
structured output only when supported, reserve context window budget, and decide
whether streamed tool-call chunks can be trusted.

Model selection should be explicit and reusable. The harness resolves each model
call through request override, durable prior state, model hints, agent default,
registry default, and fallback policy. The selected model is recorded as a
`ResolvedModel` in the response, event stream, run status, usage/cost records,
and durable state when configured.


---

Continues in [`runtime.md`](runtime.md) (tool registry, agent loop,
middleware, host-owned state, and stores) and [`observability-overview.md`](observability-overview.md)
(structured output, events/streaming, errors, testkit, milestones).

Ephemeral corrections use `EphemeralInstructionQueue`: producers bind each
instruction to a context instance, and its middleware consumes the queue once
on the next model-request copy. Terminal hooks clear pending corrections;
admission reclaims dropped contexts. Corrections never enter durable history.
See [the queue lifecycle](../../../crates/tinyagents-harness/src/middleware/library/ephemeral_instructions/README.md).

## After-model stop policies

The [stop-hook contract](stop-hooks.md) provides ordered policies over generic
completed-call metrics, with per-context accounting and pause delivery.
