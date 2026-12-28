# ArchenaAI.Common

A modular .NET 10 foundation for semantic execution, governed tool invocation, agent orchestration, context intelligence, memory and MCP policy enforcement.

ArchenaAI is designed around deterministic execution boundaries: language models may propose work, but framework-managed side effects are performed only by registered capabilities under an explicit runtime authority.

## Modules

| Project | Responsibility |
|---|---|
| ArchenaAI.Common.Semantic.Kernel | Skills, pipelines, action contracts, immutable agent profiles, structured task contracts, context contracts, memory integration and LLM connectors |
| ArchenaAI.Common.Semantic.Runtime | Trusted execution identity, governed action gateway, human approval lifecycle, audit integration, deterministic context assembly and runtime coordination |
| ArchenaAI.Common.MCP | Runtime profiles, capabilities, authority contracts, policy evaluators and tribunal |

The Runtime project integrates Kernel and MCP. Kernel does not reference MCP, keeping semantic contracts independent from the governance implementation. Kernel-only composition registers a deny-only action gateway; actions remain disabled until AddArchenaSemanticRuntime replaces that fallback with the governed gateway.

## Specialist agent catalogue

A6 defines ten specialist specifications in `agents/`: Business Analyst, QA Lead, Software Architect, DBA, Backend Developer, Frontend Developer, Fullstack Developer, AI Engineer, DevOps Engineer and Project Manager.

- DBA is an explicit `DatabaseAdministrator` role, separate from Backend Developer and Data Engineer.
- Project Manager is a first-class A6 peer specialist using the existing `TechnicalProjectManager` role. It coordinates A4 task/QA state and evidence but does not override specialist ownership or human authority.
- Frontend owns UX/UI implementation within approved product journeys.
- Fullstack is reserved for genuinely cross-layer tasks and does not bypass specialist boundaries.
- QA Lead participates throughout all six mandatory lifecycle gates, independently traces requirements and domain risks to revision-bound verification evidence, and emits one of four explicit recommendations: Passed, Failed, ConditionallyApproved or Blocked.
- QA verification uses a proposed typed VerificationResult and typed asynchronous event contracts. Runtime/A4 remains authoritative; human QA Authority retains binding disposition. The proposed DTO, Kafka event adapter and CI/CD governance adapter are documented future integration work, not claimed as implemented.
- Every AI specialist has an accountable human counterpart. QA Lead and Project Manager operate only within the bounded A5 context assembled for the exact task and revision.
- Project Manager emits typed Git/PR action intents through A1; A2 handles required human approval before an authorized worker executes. The agent never pushes or merges directly.
- Every specialist specification includes invocation conditions, an ordered operating procedure, a role-specific review checklist, stop/escalation conditions, output and handoff contracts, and explicit human authority boundaries.
- Markdown specifications describe behaviour; they do not grant capabilities, authority, approval or tool permissions.

See [Specialist Agent Specifications](docs/architecture/specialist-agent-specifications.md), [QA Verification Governance](docs/architecture/qa-verification-governance.md), [Agent Profile Model](docs/architecture/agent-profile-model.md), [the collaboration diagram](docs/diagrams/specialist-agent-collaboration.mmd) and [the QA verification diagram](docs/diagrams/qa-verification-governance.mmd).

## Agent and task contracts

A3 introduces immutable specialist agent profiles and structured task contracts:
- Agent profiles define missions, responsibilities, boundaries, expected deliverables and collaboration requirements.
- Task contracts define intent, inputs, outputs, dependencies, constraints, risks, acceptance criteria and human decision requirements.
- Every task must include all six mandatory QA lifecycle gates, assigned to the QA Lead role.
- Human authority roles are distinct from AI specialist roles.
- Profiles and task contracts are descriptive only; they cannot grant execution permissions or approval evidence.

## Context intelligence

A5 adds deterministic, provenance-aware context assembly:
- Context requests and items carry project, repository, task, agent and source-revision scope.
- Runtime rejects cross-scope candidates rather than silently accepting or broadening retrieval.
- Sources are invoked in stable order; candidates are ranked deterministically and normalized duplicate content is suppressed.
- Hard item and estimated-token budgets reserve capacity for instructions and model output.
- Mandatory context that cannot fit causes a fail-closed assembly error; optional context is excluded with a recorded reason.
- Context is informational input and cannot grant authority, capabilities or approval.

The provider-neutral estimator is a conservative fallback, not an exact model tokenizer. Hosts should register a provider-specific estimator when available and implement authenticated `IContextSource` adapters for their project, task, repository and evidence stores. See [Context Intelligence](docs/architecture/context-intelligence.md) and [Context Intelligence Security](docs/security/context-intelligence-security.md).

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
services.AddArchenaContextIntelligence();

// Host-provided adapters:
services.AddScoped<IContextSource, ProjectContextSource>();
services.AddScoped<IContextSource, TaskContextSource>();
```

The host owns source authentication and authorization. Context source adapters must enforce access control before retrieval and return items carrying the exact requested project, repository, task, agent and revision scope.

## Model provider integration (A7.2)

A7.2 adds provider-neutral model request/response contracts, explicit model capability requirements, streaming events and a Runtime provider registry. The registry resolves only the configured provider and never falls back to another vendor. Model tool calls are untrusted proposals; all managed side effects remain behind A1 and A2.

Concrete provider adapters are isolated assemblies using the official vendor SDKs: `OpenAI`, `Anthropic` and `Google.GenAI`. Those SDK dependencies do not enter Kernel or the shared Runtime registry. The legacy `ILLMConnector` remains compatible and is not silently redirected.

See [Model Provider Integration](docs/architecture/model-provider-integration.md), [Model Provider Security Boundary](docs/security/model-provider-boundary.md) and [the provider integration diagram](docs/diagrams/model-provider-integration.mmd).

## Documentation
- [Governed action execution architecture](docs/architecture/governed-action-execution.md)
- [Human approval lifecycle](docs/architecture/human-approval-lifecycle.md)
- [Agent profile model](docs/architecture/agent-profile-model.md)
- [Specialist Agent Specifications](docs/architecture/specialist-agent-specifications.md)
- [QA Verification Governance](docs/architecture/qa-verification-governance.md)
- [QA verification governance diagram](docs/diagrams/qa-verification-governance.mmd)
- [Structured task contracts](docs/architecture/structured-task-contracts.md)
- [Context Intelligence](docs/architecture/context-intelligence.md)
- [Context Intelligence Security](docs/security/context-intelligence-security.md)
- [Context assembly diagram](docs/diagrams/context-intelligence.mmd)
- [Specialist collaboration diagram](docs/diagrams/specialist-agent-collaboration.mmd)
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
A1 governed action execution, A2 human approval, A3 specialist and task contracts, A4 deterministic task orchestration, A5 context intelligence and the A6 ten-profile specialist catalogue are represented in this repository. Provider-backed context sources and exact model tokenization remain host integration responsibilities.

## License
MIT.
