# ArchenaAI.Common

A modular .NET 10 foundation for semantic execution, governed tool invocation, agent orchestration, memory and MCP policy enforcement.

ArchenaAI is designed around deterministic execution boundaries: language models may propose work, but framework-managed side effects are performed only by registered capabilities under an explicit runtime authority.

## Modules

| Project | Responsibility |
|---|---|
| ArchenaAI.Common.Semantic.Kernel | Skills, pipelines, action contracts, immutable agent profiles, structured task contracts, memory integration and LLM connectors |
| ArchenaAI.Common.Semantic.Runtime | Trusted execution identity, governed action gateway, human approval lifecycle, audit integration and runtime coordination |
| ArchenaAI.Common.MCP | Runtime profiles, capabilities, authority contracts, policy evaluators and tribunal |

The Runtime project integrates Kernel and MCP. Kernel does not reference MCP, keeping semantic contracts independent from the governance implementation. Kernel-only composition registers a deny-only action gateway; actions remain disabled until AddArchenaSemanticRuntime replaces that fallback with the governed gateway.

## Agent and task contracts
A3 introduces immutable specialist agent profiles and structured task contracts:
- Agent profiles define missions, responsibilities, boundaries, expected deliverables and collaboration requirements.
- Task contracts define intent, inputs, outputs, dependencies, constraints, risks, acceptance criteria and human decision requirements.
- Every task must include all six mandatory QA lifecycle gates, assigned to the QA Lead role.
- Human authority roles are distinct from AI specialist roles.
- Profiles and task contracts are descriptive only; they cannot grant execution permissions or approval evidence.

Actual specialist Markdown specifications and deterministic multi-agent execution remain subsequent checkpoints. See [agent profile model](docs/architecture/agent-profile-model.md), [structured task contracts](docs/architecture/structured-task-contracts.md) and [agent authority boundaries](docs/security/agent-authority-boundaries.md).

## Governed action execution
Every ArchenaAI-managed action invocation must pass through IActionExecutionGateway. The LLM planner only parses a proposal; it does not resolve or invoke an action directly.

The gateway requires:
- An action registered as IGovernedAction with complete capability and architectural metadata.
- A trusted host-provided IActionExecutionIdentityResolver.
- A current authority token issued to the resolved actor.
- A runtime profile that allows the requested capability.
- The mandatory MCP capability authorization evaluator.
- Revocation validation for revocable authority tokens.
- A valid, request-bound and single-use human approval when action metadata or capability constraints require it.
- A successful pre-execution audit write.

Unconfigured or unresolved security dependencies fail closed. The default revocation validator rejects revocable tokens until a host supplies a revocation store. The default approval validator rejects approval-required actions until the host configures the A2 durable approval lifecycle.

The default logging audit sink is operational telemetry, not an immutable or regulated audit store. The approval ledger is separate and authoritative for human decisions.

## Human approval
A2 adds a Runtime-owned human approval lifecycle:
- Human principals and approver authority are resolved by the host.
- Self-approval and self-rejection are prohibited.
- Approval is bound to the exact action, capability, requester, authority token, correlation ID, input and canonical arguments.
- Pending and approved requests expire.
- Decisions are immutable and attributable.
- An approved request is atomically consumed once before action invocation.
- A durable host-provided IApprovalRequestStore is mandatory; no in-memory production fallback is registered.

See [Human approval lifecycle](docs/architecture/human-approval-lifecycle.md), [approval security model](docs/security/human-approval-lifecycle.md), and the [versioned diagrams](docs/diagrams/).

## Composition
```csharp
services.AddArchenaKernel(configuration);
services.AddArchenaSemanticRuntime();

// Host-provided durable and trusted adapters:
services.AddScoped<IApprovalRequestStore, DurableApprovalRequestStore>();
services.AddScoped<IApprovalAuthorityResolver, HostApprovalAuthorityResolver>();

services.AddArchenaHumanApproval();
services.AddScoped<IActionExecutionIdentityResolver, HostActionExecutionIdentityResolver>();
```

The identity resolver is a host responsibility. It must use authenticated request or agent execution state and must never trust actor identifiers, authority tokens, runtime profiles or approval decisions supplied by LLM output.

## Documentation
- [Governed action execution architecture](docs/architecture/governed-action-execution.md)
- [Human approval lifecycle](docs/architecture/human-approval-lifecycle.md)
- [Agent profile model](docs/architecture/agent-profile-model.md)
- [Structured task contracts](docs/architecture/structured-task-contracts.md)
- [Agent authority boundaries](docs/security/agent-authority-boundaries.md)
- [Action execution security model](docs/security/action-execution-governance.md)
- [Human approval security model](docs/security/human-approval-lifecycle.md)
- [Governed action authoring](docs/development/action-authoring.md)
- [Architecture diagrams](docs/diagrams/README.md)
- [Semantic Kernel documentation](src/ArchenaAI.Common.Semantic.Kernel/README.md)
- [Semantic Runtime documentation](src/ArchenaAI.Common.Semantic.Runtime/README.md)
- [MCP governance documentation](src/ArchenaAI.Common.MCP/README.md)

## Engineering standards
- .NET 10 and C# 14.
- Nullable reference types and deterministic builds.
- Central Package Management.
- xUnit and FluentAssertions.
- Fail-closed authorization and explicit cancellation propagation.
- One invocation per authorized execution request; no implicit retry after an ambiguous side effect.

## Status
A1 governed action execution and A2 human approval lifecycle are implemented. A3 establishes immutable agent profiles and structured task contracts. Deterministic multi-agent orchestration, specialist Markdown definitions and end-to-end traceability remain separate checkpoints.

## License
MIT.
