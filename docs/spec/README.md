# TinyAgents System Specification

TinyAgents is a small, provider-neutral agent harness for Rust. It takes its
shape from LangChain (models, tools, middleware, structured output, streaming,
usage/cost) — rebuilt as ordinary, typed Rust. The system is organized as
focused workspace packages:

1. the harness
2. reusable harness tools
3. the registry
4. durable sessions
5. host-neutral session runtime
6. host-neutral orchestration

The goal is to make agent systems easy to define, inspect, run, test, and
serialize without hiding the Rust types that make production systems reliable.

## Reference Positioning

TinyAgents builds on the harness model: provider-neutral models, tools,
middleware, runtime context, memory, retrieval, structured output, tracing,
usage, cost, and conformance tests for integrations.

The target architecture is layered: the harness owns model/tool execution and
policies, the session crate owns durable conversation state, and the registry
owns named capabilities. No layer should bypass another layer's safety, policy,
observability, or test contracts.

## Detailed Module Docs

- [Harness tools crate](../../crates/tinyagents-harness-tools/README.md)
- [Harness module](../modules/harness/README.md)
  - [Context](../modules/harness/context.md)
  - [Model and providers](../modules/harness/model.md)
  - [Embeddings and retrieval](../modules/harness/embeddings.md)
  - [Media generation](../modules/harness/media.md)
  - [Prompt](../modules/harness/prompt.md)
  - [Stop hooks](../modules/harness/stop-hooks.md)
  - [Tool](../modules/harness/tool.md)
  - [Tool exposure and discovery](../modules/harness/tool-discovery.md)
  - [Middleware](../modules/harness/middleware.md)
  - [Tool wrapping and execution observation](../modules/harness/middleware-tool-wrap.md)
  - [Sub-agent and orchestrator steering](../modules/harness/subagent-steering.md)
  - [Structured output](../modules/harness/structured-output.md)
  - [Limits, retry, fallback, and rate limiting](../modules/harness/limits-retry.md)
  - [Summarization](../modules/harness/summarization.md)
  - [Usage](../modules/harness/usage.md)
  - [Cost](../modules/harness/cost.md)
  - [Cache](../modules/harness/cache.md)
  - [Streaming](../modules/harness/streaming.md)
  - [Store](../modules/harness/store.md)
  - [Observability and events](../modules/harness/observability.md)
  - [Performance and capacity testing](../modules/harness/performance.md)
  - [Testkit](../modules/harness/testkit.md)
- [Registry module](../modules/registry/README.md)
  - [Design](../modules/registry/design.md)
  - [Model catalog and local snapshots](../modules/registry/model-catalog.md)
- [Session runtime module](../modules/runtime/README.md)
- [Runtime comparison and execution plan](../runtime-comparison/README.md)

Docs should follow the module layout. Do not place standalone specification
files directly in `docs/` or `docs/modules/`; each high-level topic should have
its own directory with a `README.md` entrypoint and any supporting files beside
it.

## Design Goals

- Make simple agent workflows concise.
- Make agent workflows explicit, inspectable, and testable.
- Keep model providers, tools, memory, and tracing behind stable traits.
- Allow parent orchestrators and humans to steer orchestrator agents and
  sub-agents through typed, policy-checked, observable commands.
- Prefer deterministic state transitions around inherently nondeterministic LLM
  calls.

## Module 1: Harness

The harness is the provider-neutral runtime for model calls, tools,
middleware, structured output, streaming, usage/cost, retry/limits, cache,
memory/embeddings, sub-agents, and steering. See
[`harness-spec.md`](harness-spec.md) for the full specification (core types,
model/tool/message abstractions, agent loop, middleware, memory, structured
output, observability, and testability), and
[`docs/modules/harness/README.md`](../modules/harness/README.md) for the
per-topic implementation docs.

Per-tool deadlines are opt-in at the harness boundary through
`AgentHarness::with_tool_timeout_settings`. A tool's `ToolTimeout` policy is
resolved from the final post-middleware call: `Inherit` uses the shared dynamic
default, `Millis` is clamped and padded with configured grace, and `Unbounded`
has no per-tool deadline. Expiry is a recoverable tool result returned to the
model; only the enclosing run wall-clock deadline aborts the run.

Tool schemas are advertised by exposure, not by registration. Initially only
`ToolExposure::Direct` tools appear in a request's `tools` array; `Deferred`
tools are indexed per run and reached through the intrinsic `tool_search`
bridge; a revealed tool is called by its own name, so policy and authorization
see the true name with nothing to unwrap. Search matches gain
typed declarations on later requests and are recorded in the transcript for
resume. The `tools` array stays stable between discoveries when no per-turn
exposure middleware changes the advertised set.
`RunPolicy::tool_schemas` optionally projects and byte-budgets every schema.

## Package Layout

The repository root is a virtual Cargo workspace. There is no `tinyagents`
compatibility facade: applications depend directly on the packages whose APIs
they use. Shared runtime errors live in `tinyagents-harness`.

```text
crates/
  tinyagents-harness/           # models, tools, middleware, providers, runtime
  tinyagents-harness-tools/     # reusable tool implementations and stateful support
  tinyagents-tasks/             # detached-task registry, task stores, orchestration tools
  tinyagents-registry/          # named capabilities and model catalog
  tinyagents-session/           # durable session history and run ledger
  tinyagents-definition/        # host-owned agent definition vocabulary
  tinyagents-runtime/           # host-neutral stateful harness sessions
  tinyagents-orchestration/     # host-neutral multi-agent composition over harness+session
  tinyagents-integration-tests/ # cross-crate tests and runnable examples
```

Provider implementations (OpenAI and the OpenAI-compatible endpoints for
Anthropic, Ollama, DeepSeek, Groq, xAI, OpenRouter, Together, and Mistral)
are available through the harness. The optional
[Bedrock adapter](../../crates/tinyagents-harness/src/providers/bedrock/README.md)
lives under `crates/tinyagents-harness/src/providers/`. Enable the harness
`bedrock` feature for the AWS signer and binary event decoder. The integration
package forwards that feature for its opt-in `live_bedrock` test. Tracing calls
and the direct `tracing` dependency are disabled unless a package's `tracing`
feature is enabled.

## Milestones

All four milestones below have shipped as of v1.5.0.

### Milestone 1: Core Runtime (shipped)

Chat message primitives, the model and tool traits, and the initial
test/example suite. The original state-graph runtime was removed in TinyAgents
#61.

### Milestone 2: Harness (shipped)

The `AgentHarness` type, model and tool registries, run context, callback
events, run status store, durable event journal, cache-backed observability
projections, and mock model/tool testkit utilities.

### Milestone 3: Provider Integrations (shipped)

OpenAI and OpenAI-compatible provider adapters (Anthropic, Ollama, DeepSeek,
Groq, xAI, OpenRouter, Together, Mistral), plus the offline deterministic
mock provider.

### Milestone 4: Production Runtime Features (shipped)

Streaming events, session checkpointing and resume support, an event journal
with listener replay, and an embedded Langfuse tracing integration. The graph
run status store and graph exporter were removed in TinyAgents #61.

## Open Questions

Historical decisions that have since been settled, kept for context:

- Providers remain modules of `tinyagents-harness`. Drivers with additional
  runtime dependencies, including Bedrock, can be feature gated.
- Memory and embeddings are async, matching the rest of the harness surface.


Transcript accounting preserves cost provenance in durable usage records.
Hosts should use `TranscriptSpend::cost_split` to separate charged or estimated
amounts from unpriced usage, and `thread_spend_in` for full-history accounting.
See the [transcript contract](../../crates/tinyagents-session/src/transcript/README.md#spend-and-cost-provenance-spendrs).

- [Transcript execution projections](../../crates/tinyagents-runtime/src/transcript/README.md): mechanical typed-row conversion; durable codecs remain host-owned.
