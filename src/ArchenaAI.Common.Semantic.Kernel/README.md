# ArchenaAI Semantic Kernel

The Semantic Kernel provides framework-independent contracts and primitives used by ArchenaAI skills, pipelines, tasks and agent reasoning.

## Responsibilities
- Typed skill registration and execution.
- Composable pipeline behaviors.
- LLM connector contracts.
- Action descriptors and action registration.
- Governed action request/result contracts.
- Immutable agent profiles and structured task contracts.
- Memory integration points and semantic orchestration primitives.

The Kernel does not reference the MCP project. It declares IActionExecutionGateway; the Semantic Runtime implements that gateway and connects it to MCP governance. Kernel-only registration supplies a deny-only fallback so existing service providers remain valid without enabling action execution. AddArchenaSemanticRuntime replaces that fallback with the governed implementation.

## Agent profiles and task contracts
AgentProfile defines a specialist's mission, responsibilities, explicit boundaries, expected deliverable types and required collaborators. AgentProfileRegistry is thread-safe and rejects duplicate profile identifiers.

StructuredTaskContract captures task intent, ownership, input references, deliverables, acceptance criteria, dependencies, constraints, risks, mandatory QA lifecycle gates and human authority requirements.

These contracts are descriptive and immutable. They do not grant capabilities, issue authority tokens, represent human approval, or invoke actions. Every task must include all mandatory QA gates, assigned to the QA Lead role. Human authority roles remain distinct from AI specialist roles.

The ten A6 specialist Markdown specifications are maintained in [agents/](../../agents/) and documented in [Specialist Agent Specifications](../../docs/architecture/specialist-agent-specifications.md). The catalogue includes an explicit `DatabaseAdministrator` role. It is distinct from `BackendDeveloper` and `DataEngineer`. Project Manager is a first-class specialist using the existing `TechnicalProjectManager` role; it coordinates A4 state but has no authority to override human counterparts.

The Markdown files provide operational specialist contracts: invocation criteria, role-specific procedures, review checklists, stop conditions, output/handoff formats and QA obligations. QA Lead is a read-only reviewer with structured findings and PR verdicts. These instructions describe behaviour; they do not grant capabilities, authority, approval or tool permissions. The host remains responsible for typed profile registration and runtime provider/tool binding.

See [Agent Profile Model](../../docs/architecture/agent-profile-model.md), [Structured Task Contracts](../../docs/architecture/structured-task-contracts.md) and [Agent Authority Boundaries](../../docs/security/agent-authority-boundaries.md).

## Model provider contracts (A7.2)

The Kernel defines immutable, provider-neutral model targets, conversation messages, generation options, tool definitions, model requests/responses, usage, finish reasons, streaming updates and capability requirements. `IModelProviderAdapter` is the only provider-facing contract. Tool calls returned by a provider are untrusted proposals and never execute in Kernel.

No vendor SDK, provider credential, HTTP client or provider-specific DTO is referenced by Kernel. Official SDK dependencies belong in separate provider adapter assemblies. The legacy `ILLMConnector` remains available for existing consumers and is not implicitly migrated.

See [Model Provider Integration](../../docs/architecture/model-provider-integration.md) and [Model Provider Security Boundary](../../docs/security/model-provider-boundary.md).

## Action execution boundary
The LLM action planner parses an action proposal and submits an ActionExecutionRequest to IActionExecutionGateway. It never resolves an IAction or invokes an action itself.

An executable action must implement IGovernedAction and provide an ActionGovernanceDescriptor containing action/capability identifiers, origin/target components and layers, responsibility domains, human-approval requirement and risk classification.

The registry exposes descriptors for discovery. Invocation requires a permit created by the Semantic Runtime after authorization. Legacy IAction implementations may remain registered for discovery, but the governed gateway rejects them until governance metadata is supplied.

## Composition
```csharp
services.AddArchenaKernel(configuration);
services.AddArchenaSemanticRuntime();
services.AddScoped<IActionExecutionIdentityResolver, HostActionExecutionIdentityResolver>();
```

The identity resolver is a host responsibility. It must use authenticated request or agent execution state and must never trust actor identifiers, authority tokens, runtime profiles or approval decisions supplied by LLM output.

## Execution result semantics
ActionExecutionResult distinguishes Succeeded, Denied, ApprovalRequired, InvalidRequest and Failed. A successful action whose final audit write fails remains marked as executed with AuditRecorded = false, avoiding an unsafe retry implication.

## Documentation
See [governed action execution](../../docs/architecture/governed-action-execution.md), [action authoring](../../docs/development/action-authoring.md) and the [architecture diagrams](../../docs/diagrams/README.md).
