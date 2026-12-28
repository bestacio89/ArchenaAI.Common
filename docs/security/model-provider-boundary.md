# A7.2 — Model Provider Security Boundary

## Trust model

Model providers are external, untrusted inference services. Their responses, tool-call proposals, finish reasons, usage metadata and provider-returned content are untrusted input.

A provider adapter is a protocol translator. It is not an authorization component, action executor, task scheduler or source of human identity.

## Mandatory controls

1. **Explicit provider selection:** host configuration chooses the provider and model. A model response cannot change either.
2. **No fallback:** missing adapters, unsupported capabilities and provider failures are surfaced. Runtime must not silently switch provider, model or API surface.
3. **Capability validation:** capabilities are resolved for the exact model target. Request requirements must be supported before invocation.
4. **Tool proposal isolation:** tool definitions describe available proposal shapes only. A returned tool call is data, not permission or an executable command.
5. **Single governed side-effect path:** every ArchenaAI-managed side effect remains subject to A1. Approval-required operations remain subject to A2. Provider adapters must never invoke tools or instantiate the governed action permit.
6. **No lifecycle authority:** provider responses cannot change A4 task or QA state, provide human QA disposition, issue authority tokens or approve requests.
7. **Secret isolation:** credentials are supplied through host-managed secret/configuration mechanisms. They must not be embedded in Kernel contracts, model messages, agent Markdown, task contracts or logged request payloads.
8. **Data minimization:** adapters and diagnostics must not log prompts, conversation content, tool arguments, secrets or returned private context by default. Correlation IDs and non-sensitive operational metadata are preferred.
9. **Cancellation:** provider operations must honor the supplied cancellation token. Runtime execution-loop timeout and retry policy are owned by later execution work; uncertain tool side effects are never retried automatically.
10. **Failure transparency:** adapters preserve provider error classification and cancellation semantics. Unknown finish reasons remain unknown; malformed responses fail rather than being coerced into successful completions.

## Capability claims

A capability declaration is not a permission grant. It states only that a provider/model can represent a requested model operation. It does not authorize the resulting tool call.

Provider adapters must not infer capability from model-generated text. Capability declarations come from adapter implementation and trusted model/provider metadata. If a capability cannot be established, the adapter must report it as unsupported or unknown.

## SDK boundary

Vendor SDK types and authentication objects stay within their provider-specific adapter assembly. Kernel contracts contain no vendor SDK types. The shared Runtime registry resolves adapters by canonical provider ID and does not expose SDK clients.

Provider-specific extensions must be explicit, reviewed and isolated. An adapter must not silently translate a required feature into a weaker provider behavior.

## Relationship to existing governance

- A1 remains the only governed gateway for ArchenaAI-managed side effects.
- A2 remains the request-bound human approval lifecycle.
- A3 remains the immutable task contract.
- A4 remains the authoritative task and QA lifecycle.
- A5 remains the bounded, provenance-aware context package.
- A6 specialist Markdown remains descriptive and cannot grant capabilities.
- A7.2 supplies model I/O contracts only; A7.3/A7.4 execution work will consume them under Runtime governance.

## Operational requirements for concrete adapters

Each SDK-backed adapter must:
- Validate the requested provider ID and model ID.
- Map all supported message roles and preserve conversation order.
- Reject unsupported roles, output modes and tool semantics.
- Return only complete tool-call proposals.
- Preserve provider usage when supplied and never invent missing token counts.
- Normalize finish reasons without turning unknown outcomes into success.
- Propagate cancellation and provider exceptions.
- Avoid logging sensitive payloads.
- Be tested with deterministic fake SDK transports and malformed/partial provider responses.
