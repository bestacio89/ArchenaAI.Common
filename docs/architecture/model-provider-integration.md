# A7.2 — Model Provider Integration

## Purpose

A7.2 establishes the provider-neutral model contract and the Runtime adapter registry. It gives the future agent execution loop one explicit interface for selecting a provider, submitting a bounded conversation, receiving normalized output and collecting model-specific capability information.

This is a provider boundary, not an agent execution loop. It does not schedule tasks, interpret model output as authority, execute tools or mutate A4 lifecycle state.

## Dependency direction

```text
Host configuration
      |
      v
Semantic Runtime — IModelProviderRegistry
      |
      v
IModelProviderAdapter
      |
      +---- Provider-specific adapter assembly
      |           |
      |           v
      |       Official vendor SDK
      |
      v
Provider-neutral Kernel model contracts
```

- Kernel owns immutable provider-neutral request, response, message, generation, tool proposal, usage, stream and capability contracts.
- Runtime owns explicit adapter registration and provider resolution.
- Each provider adapter owns its vendor SDK, native request/response mapping, authentication integration and provider-specific error translation.
- Host configuration selects provider and model. The model cannot select or change its own provider.
- Kernel does not reference Runtime, MCP or vendor SDKs.

## Contracts

`ModelTarget` identifies an explicit provider ID and model ID. Provider IDs are normalized to a stable lowercase identifier. Model IDs remain provider-native strings.

`ModelRequest` carries:
- Correlation ID.
- Immutable conversation messages with System, Developer, User, Assistant and Tool roles.
- Maximum output token allocation and optional sampling parameters.
- Optional JSON schema output requirement.
- Declared tool definitions with JSON object parameter schemas.
- Explicit parallel-tool-call preference.
- Capabilities inferred from the request and any additional caller requirements.

Request collections are snapshotted. Invalid identifiers, duplicate tool names, invalid JSON schemas and impossible parallel-tool requests are rejected at construction.

`ModelResponse` carries normalized content, finish reason, optional provider usage and complete tool-call proposals. Provider-specific unknown finish reasons remain `Unknown`; adapters must not silently map unknown states to success.

`ModelStreamUpdate` represents text deltas, complete tool-call proposals and terminal completion. A streaming adapter must emit complete tool-call arguments, not partial JSON fragments, and must not emit updates after its terminal completion event. Cancellation and provider failures are propagated.

## Capability negotiation

Capabilities are model-specific, not merely provider-wide. Adapters resolve capabilities for the exact `ModelTarget` and report hard context/output limits when known.

The request automatically requires:
- Tool calling when tool definitions are supplied.
- Parallel tool calling when explicitly requested.
- Developer-message support when Developer messages are present.
- Structured and JSON-schema output when a schema is supplied.

A caller or future Runtime execution service must compare required capabilities with the adapter's declared support before invoking the model. Unsupported or unknown requirements fail closed. No silent downgrade, model substitution or provider fallback is permitted.

Capability declarations must describe functionality represented by the contract. A provider-specific feature that is not represented by the common contract remains an adapter-specific extension or a separately designed contract addition; it must not be hidden in arbitrary metadata.

## Provider SDK strategy

Provider SDK dependencies belong in separate provider adapter assemblies, never in Kernel or the shared Runtime registry.

The intended official SDK package boundaries are:
- OpenAI: `OpenAI`.
- Anthropic: `Anthropic` (the official Anthropic C# SDK; do not use the older unofficial `Anthropic.SDK` package as the official integration).
- Google: `Google.GenAI`.

Each adapter maps the vendor's native API directly. We do not force all providers through an OpenAI-compatible REST endpoint or a shared vendor SDK wrapper. SDK versions are centrally managed when each adapter assembly is introduced. Provider-specific SDK upgrades must not change Kernel contracts unless an actual cross-provider semantic change is required.

The Google SDK currently labels its Interactions API surface experimental. The first adapter should use a stable supported API surface unless an explicit later checkpoint approves the preview dependency. Provider-specific advanced features remain visible through capability metadata rather than being erased to fit the lowest common denominator.

A7.2's current foundation introduces the adapter interface and registry; concrete SDK-backed provider assemblies are separate implementation slices. This keeps SDK churn out of the contract foundation and allows each provider adapter to be tested against its own native API.

## Registry and composition

The Runtime registry:
- Is built from explicit host registrations.
- Rejects duplicate canonical provider IDs.
- Resolves only the requested provider.
- Exposes a stable, sorted provider ID snapshot.
- Throws when a requested provider is absent.
- Does not choose a default or fall back to another provider.

Example host composition:

```csharp
services.AddArchenaModelProviders();
services.AddArchenaModelProvider<HostOpenAiModelProviderAdapter>();
services.AddArchenaModelProvider<HostAnthropicModelProviderAdapter>();
services.AddArchenaModelProvider<HostGoogleModelProviderAdapter>();
```

The example names represent host/provider adapter implementations; this checkpoint does not ship those concrete SDK adapters. Adapter lifetime is scoped by default so the host can safely compose scoped credentials and configuration. SDK clients may be shared within an adapter according to the vendor SDK's documented thread-safety guarantees.

## Compatibility

The legacy `ILLMConnector` and `LLMConnector` remain intact. Existing skills and `ArchenaKernel` continue using their existing connector path. A7.2 does not silently redirect legacy calls into the new provider registry. Migration requires a separate compatibility decision and tests.

## Non-goals

- Deterministic agent execution loop (A7.4 in the revised sequence).
- Task scheduling, task state transitions or QA disposition.
- Tool execution, action authorization or human approval.
- Provider SDK packages in Kernel or Runtime.
- MCP transport or worker registration.
- Multimodal payloads.
- Provider-specific automatic retries or failover.
- Exact token estimation; A5 retains its estimator abstraction and host-selected tokenizer.

## Validation

Contract tests cover immutable request snapshots, identifier and JSON validation, capability inference, generation bounds, finish reasons, usage metadata and streaming event shape.

Registry tests cover duplicate registration, canonical resolution, deterministic enumeration, missing-provider failure and scoped DI composition. Provider adapter projects must add native SDK mapping tests and mock HTTP/transport tests without requiring live provider credentials in the unit-test suite.
