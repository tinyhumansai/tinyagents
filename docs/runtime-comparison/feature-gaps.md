# Consolidated Feature Gaps

Cross-runtime view of what LangGraph/LangChain (LG), Pydantic AI (PA) and pi
have that TinyAgents lacks or only partly has, with a layer decision for each.
Per-runtime detail, API shapes and code excerpts live in
[`pydantic-ai.md`](pydantic-ai.md) and [`pi.md`](pi.md). LangGraph references
in this historical gap inventory describe the external project.

Layer legend: **RT** = TinyAgents runtime (crate named), **OH** = OpenHuman,
**RT+OH** = primitive in the runtime, policy/UI in OpenHuman.

Value is ranked 1 (highest) to 3. "Existing seam" names what we already have
that the feature would extend.

## A. Agent-loop control and human-in-the-loop

| # | Gap | Who has it | Source | Existing seam | Layer | Value | Status |
|---|---|---|---|---|---|---|---|
| A1 | Middleware control outcomes: hooks return state updates and may `jump_to` model/tools/end; wrap hooks return commands; tools return `Command`; `return_direct`; `terminate` / `should_stop_after_turn` hints | LG, pi | LG §3.1, pi §4.4, `sdk-gaps/orchestration.md` §13 | `MiddlewareControl::{StopWithFinal, Interrupt}`, `MiddlewareModelOutcome` (`#[non_exhaustive]`) | RT harness | 1 | shipped |
| A2 | Deferred tool calls as a typed, resumable output: `DeferredToolRequests{calls, approvals, metadata}` / `DeferredToolResults` with per-call ids, approve / edit-args / reject / respond decisions, external execution (`CallDeferred`), durable across process restart | PA, LG (HITL middleware) | PA §3.2, LG §3.2 | `HumanApprovalMiddleware` (`Fn(&ToolCall) -> bool`), `Err(Interrupted)`, graph `Interrupt`, delegation `PendingApproval`, `ToolPolicy.access.approval_required` | RT+OH (OpenHuman `security/approval::ApprovalGate` becomes a handler) | 1 | shipped |
| A3 | Output-validation retry loop: validator raises `ModelRetry`, loop re-asks with the error, bounded by `retries.output`; unified retry/`ToolFailed` vocabulary for tool errors, arg errors and output errors | PA | PA §3.1, §4 | `StructuredOutcome.error`, `structured/repair.rs`, `InvalidArgsPolicy`; docs already promise `StructuredOutputErrorPolicy` | RT harness | 1 | shipped |
| A4 | Steering and follow-up as two message lanes polled at turn boundaries with `QueueMode` (one-at-a-time / all); follow-ups run "one more turn" after the agent would stop | pi, PA (`ctx.enqueue`) | pi §4.4 | `RunQueue{Steer, Followup, Collect}` (no consumer), `SteeringCommand` | RT harness (+ OpenHuman `agent/harness/run_queue` moves down) | 1 | shipped |
| A5 | Agent loop compiled to a graph runtime so checkpoints, interrupts, streaming and time travel apply to the loop itself; step iteration (`agent.iter()`) | LG (`create_agent` → `StateGraph`), PA (`iter`, `UserPromptNode`…) | LG §4, PA §4 | Removed with the graph crate in TinyAgents #61; no current implementation | Runtime | 2 | descoped: the graph crate and `GraphLoopDriver` were removed; harness runs use the direct loop |
| A6 | Prompted / union / output-function structured modes; `EndStrategy` when output tools and function tools co-occur | PA, LG (`AutoStrategy`) | PA §3.8 | `StructuredStrategy::{ProviderSchema, ToolCall}` | RT harness | 3 | shipped |
| A7 | `interrupt_before/after` selectors, `interrupt(response_schema)`, graceful drain (`RunControl`) | LG | LG §3.8 | harness steering and cancellation primitives | Runtime | 3 | partial: direct-loop steering is supported; graph selectors and checkpointed interrupt routing are not |

## B. Tools

| # | Gap | Who has it | Source | Existing seam | Layer | Value | Status |
|---|---|---|---|---|---|---|---|
| B1 | `ToolRuntime` parity: tool sees `call_id`, store, state view, stream writer, execution info | LG, PA (`RunContext`) | LG §3.6 | `ToolExecutionContext{run_id, thread_id, depth, events, cancel, workspace}`, `tool/injected.rs` | RT harness | 1 | shipped |
| B2 | Rich tool return: model-visible value + separate multimodal follow-up content + app metadata / artifact never shown to the model | PA (`ToolReturn`), LG (`ToolMessage.artifact`) | PA §3.3, LG §3.6 | `ToolContent::{Text, Json}` (vendor tinytools), `artifacts/`, `handoff.rs` | RT tinytools+harness | 1 | shipped |
| B3 | Composable toolsets: `Combined`, `Filtered`, `Prefixed`, `Renamed`, `Prepared`, `ApprovalRequired`, `External`; per-tool `prepare` hook; toolset carries its own instructions | PA | PA §3.4 | `ToolRegistry`, `ToolAllowlistMiddleware`, `DynamicToolSelectionMiddleware`, `ToolExposure` | RT harness (OpenHuman `agent/tool_policy.rs` shrinks to predicates) | 2 | shipped |
| B4 | Generic MCP client (stdio / streamable HTTP / SSE), prefixes, sampling, elicitation, `process_tool_call`, config-file loading | PA, LG (`langchain.mcp`) | PA §3.5, LG §3.10 | MCP only inside `providers/claude_code`; OpenHuman has `mcp/` | RT new crate (`tinytools-mcp`); server config/auth UI in OH | 2 | OpenHuman |
| B5 | Tool replay classification (`replay: never \| safe`) and a per-call tool-effect ledger (`started / completed / failed`, idempotency key) for crash recovery | pi, PA (`StepPersistence`) | pi §4.7, PA §3.11, `sdk-gaps/tools.md` §1 | `ToolPolicy.runtime`, `PendingWrite`, session run ledger, `append_interrupted_partial` | RT harness+session; OH decides idempotency for its tools | 2 | shipped |
| B6 | Transcript-carried system-prompt sections and tool add/remove patches (`SystemMessage.sections/toolsAdded/toolsRemoved`, `declareToolChanges`) so dynamic tools are cache-aware and replayable | pi | pi §4.1 | `PromptSegment`, `ToolsFiltered` event, `ModelProfile` | RT tinyinference+harness; OH chooses the tools | 2 | shipped |
| B7 | Provider-executed (builtin) tools as content parts: web search, code execution, image generation | PA, LG (provider tool search) | PA §2 | none in `ContentBlock` | RT tinyinference | 3 | OpenHuman |

## C. Streaming and events

| # | Gap | Who has it | Source | Existing seam | Layer | Value | Status |
|---|---|---|---|---|---|---|---|
| C1 | Block-indexed stream events (`text/thinking/toolcall _start/_delta/_end` with `content_index`), error terminals that carry the partial assistant message and stop reason | pi | pi §4.2, `sdk-gaps/streaming.md` §3 | `ModelStreamItem::{MessageDelta, ToolCallDelta, UsageDelta, Completed}` | RT tinyinference+harness | 1 | shipped |
| C2 | Compact durable frame codec + reducer for partial messages (crash recovery, reconnecting clients) | pi | pi §4.2 | `AgentEvent::ModelDelta` journaled, `HarnessEventJournal` | RT harness | 2 | partial (frame codec/reducer shipped and journaled; `ToolProgress`/`on_tool_delta` still has no real mid-execution caller pending a tinytools progress seam) |
| C3 | Unified stream envelope with `ns`/`seq`, `tasks` and `checkpoints` stream modes, projections (`stream.messages`, `stream.tool_calls`, `stream.subagents`) | LG | LG §3.5 | harness event streams and session records | RT harness+session; OH keeps format adapters | 2 | partial: direct harness events and session streams are available; graph projections were removed in TinyAgents #61 |
| C4 | OpenTelemetry GenAI semantic-convention sink | PA | PA §3.12 | Langfuse exporter, `JournalSink` | RT harness optional feature | 3 | OpenHuman |

## D. Graph runtime scope

The graph-specific durability gaps in this comparison were descoped when the
TinyAgents graph crate was removed in #61. The current workspace does not ship
graph execution, graph streams, graph checkpointing, or graph task policies.

## E. Sessions and context

| # | Gap | Who has it | Source | Existing seam | Layer | Value | Status |
|---|---|---|---|---|---|---|---|
| E1 | Conversation entry tree: `id/parent_id`, in-place branching, labels, fork/clone with `parent_session`, `BranchSummaryEntry`, context projection that never reads past the newest compaction | pi | pi §4.3 | `tinyagents-session` keeps linear transcripts; the former graph `fork_state` API was removed in #61 | RT session; `/fork`, `/tree`, labels UI in OH | 2 | removed |
| E2 | Compaction rules: cut points at user/assistant boundaries, `keep_recent_tokens`, split turns, iterative summaries, durable `CompactionRecord{first_kept, tokens_before, usage}`, overflow classifier → compact → retry same turn, hook may decline/replace | pi, PA (`Compaction` capability), LG (`SummarizationMiddleware`) | pi §4.5 | `summarization/` (policy, trim, pairing, `Summarizer`), `ContextCompressionMiddleware`, `MicrocompactMiddleware` | RT harness+session; summary prompt wording in OH | 2 | shipped |
| E3 | Cross-provider handoff transform: record `origin{provider, api, model}` on assistant messages; drop/convert thinking, normalise tool-call ids, downgrade images per target profile | pi | pi §4.6 | `AssistantMessage.id`, `ContentBlock::Thinking` doc note | RT tinyinference+harness | 2 | shipped |
| E4 | `sanitize_history()` for untrusted client-supplied history (strip system prompts, non-HTTP file URLs, dangling tool calls) | PA | PA §5 | `summarization/trim.rs` orphan handling | RT harness (cheap helper); transport in OH | 3 | OpenHuman |
| E5 | Custom transcript roles / entries (`Message::Custom{kind, payload, display}`) filtered at request-build time | pi | pi §4.9 | `ToolMessage.artifact`, `ContentBlock::ProviderExtension` | RT tinyinference | 3 | shipped |

## F. Models and providers

The optional harness [Bedrock adapter](../../crates/tinyagents-harness/src/providers/bedrock/README.md)
now covers the Bedrock part of F4, including native Runtime APIs and Mantle.
The other providers and generalized OAuth flows remain separate work.

| # | Gap | Who has it | Source | Existing seam | Layer | Value | Status |
|---|---|---|---|---|---|---|---|
| F1 | `ModelProfile` as behaviour: `json_schema_transformer`, `default_structured_output_mode`, `prompted_output_template`, `thinking_tags` parsing, per-API compat matrix (~30 flags), `thinking_level_map` | PA, pi | PA §3.6, pi §4.8 | `ModelProfile` + `CapabilitySet` (capability data), `SchemaPreparation`, `ReasoningConfig` | RT tinyinference | 2 | shipped |
| F2 | Generated model catalog (models.dev) with tiered pricing, `refresh_models()`, availability filtered by resolved auth | pi, PA (`genai-prices`) | pi §4.8 | `ModelCatalogEntry`, `ModelPricing` | RT registry+tinyinference | 2 | shipped |
| F3 | Audio / video / document content blocks in the message model, SSRF-guarded URL download | PA | PA §3.9 | `ContentBlock::Image(ImageRef)`, `multimodal/` | RT tinyinference (OpenHuman `agent/multimodal.rs` markers go away) | 2 | partial (`ContentBlock::{Audio,Video,Document}` shipped; SSRF-guarded URL download is OpenHuman -- see below) |
| F4 | Provider breadth (Google, Vertex, Bedrock, Mistral native protocols), generalised OAuth flows, `CredentialStore` trait | pi (10 APIs, 41 presets, 7 OAuth flows) | pi §2, §4.8 | OpenAI + Anthropic + local in tinyinference, Codex `OAuthFlow` | RT tinyinference (trait); keychain and login UI in OH `security/credentials` | 3 | OpenHuman |
| F5 | Deferred / background model responses (`DeferredHandle`, `stop_reason: deferred`) | pi | pi §4.9 | none | RT tinyinference | 3 | shipped (vendor `ModelStreamItem::Deferred` + `ChatModel::fetch_deferred`; no adapter overrides it yet) |
| F6 | Request/response escape hatches (`on_payload`, `on_response`, `fetch` injection) | pi | pi §5 | decorators in `tinyinference-llm/model/decorators.rs` | RT tinyinference | 3 | shipped (vendor `ProviderRequestOptions{on_payload, on_response, http}`, OpenAI chat + Anthropic paths) |

## G. Testing and composition

| # | Gap | Who has it | Source | Existing seam | Layer | Value | Status |
|---|---|---|---|---|---|---|---|
| G1 | Evals: `Dataset` / `Case` / `Evaluator` trait, `LLMJudge`, span-based evaluators, report | PA (`pydantic_evals`), LG (`agentevals`) | PA §3.7 | `testkit::Trajectory` | RT new crate `tinyagents-evals`; datasets in OH | 2 | OpenHuman |
| G2 | Schema-driven `TestModel` (auto-calls every tool with generated args), process-wide `deny_network_models()` kill-switch | PA | PA §3.10 | `ScriptedModel`, `StreamingMock`, `FakeTool` | RT harness testkit + tinyinference | 3 | shipped (`SchemaDrivenModel` in harness testkit; `deny_network_models()` in vendor tinyinference) |
| G3 | Capability bundle: instructions + toolset + middleware + model defaults + exposure, loadable on demand, `from_spec`; what a "skill"/"plugin" is at runtime level | PA v2 (`Capability`) | PA §4 | `Middleware`, `AgentDefinition`, `ToolExposure::Deferred` | RT registry; discovery from disk in OH `skills/` | 2 | shipped |
| G4 | Backend conformance suites for sessions / stores run against every backend | pi (`session/testing/conformance`), LG | pi §3, `sdk-gaps/durability.md` §17 | session and store tests | RT | 3 | partial: session/store tests exist; the graph testkit and graph checkpointer conformance suite were removed in TinyAgents #61 |

## Stays in OpenHuman

These appear in the reference stacks but are harness/product concerns and
should not enter TinyAgents: filesystem / shell / search tools and their
backends; sandboxes and path permissions (`sandbox/`, `security/bubblewrap`);
`AGENTS.md`-style memory files and `SKILL.md` discovery (`memory/`,
`skills/`); extension loaders, commands, packages and UI widgets; UI protocol
adapters (AG-UI, Vercel AI); realtime voice; cron and scheduled runs
(`cron/`); credential storage and login UI; summary and system prompt wording;
approval dialogs. Deep Agents, `pydantic-ai-harness` and `pi-coding-agent`
all keep the same items out of their runtime packages.

## Things we already have that the others lack

Kept here so the plan does not regress them: channels/reducers, `Send`
fan-out with persisted args, subgraphs with namespaced checkpoints,
`map_reduce`, parallel policies (`quorum`/`race`/`compare`/`fallback`),
built-in checkpointer with `DurabilityMode` and time travel, policy-checked
`SteeringCommand` with pause latching, detached sub-agent registry,
`ToolPolicy` declarations, prompt-cache segment layout and guard middleware,
`CapabilitySet` model resolution with fallback chains, per-tool timeouts with
grace, run limits and budgets, no-progress detection, goals and task board,
and a 637-test integration suite with
checkpointer conformance.
