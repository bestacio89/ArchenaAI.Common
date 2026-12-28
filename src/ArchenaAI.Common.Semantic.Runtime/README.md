# ArchenaAI Semantic Runtime

The Semantic Runtime is the integration and execution boundary between the Kernel's action contracts and MCP governance.

## Responsibilities

- Resolve trusted actor, authority and runtime profile through a host-supplied identity resolver.
- Validate authority issue/expiry windows and revocation status.
- Adapt Kernel action metadata to MCP runtime action descriptors.
- Invoke the MCP tribunal with mandatory capability authorization.
- Enforce human approval requirements before side effects.
- Issue the internal execution permit required by the Kernel action registry.
- Emit structured authorization and execution audit events.
- Coordinate approval requests, human decisions, typed evidence and atomic single-use consumption.
- Coordinate durable task lifecycle, deterministic scheduling, specialist execution and mandatory QA barriers.
- Assemble deterministic, provenance-aware context packages from authenticated host-provided sources.

## Dependency direction

```
Semantic Kernel  ─────┐
                     ├── Semantic Runtime
MCP Governance  ─────┘
```

Kernel remains independent of MCP. Runtime references both projects and implements `IActionExecutionGateway`.

## Context intelligence

Register context assembly with:

```csharp
services.AddArchenaContextIntelligence();
services.AddScoped<IContextSource, ProjectContextSource>();
services.AddScoped<IContextSource, TaskContextSource>();
```

The host owns authenticated source adapters and must enforce access control before retrieval. Each returned item must carry the exact project, repository, task, agent-profile and source-revision scope from the request. Runtime rejects mismatches. Sources are invoked sequentially in stable identifier order, and candidates are ranked, deduplicated and bounded deterministically.

The default `ConservativeContextTokenEstimator` is a provider-neutral estimate, not an exact tokenizer. Register an `IContextTokenEstimator` implementation for the selected provider when exact token accounting is available. Mandatory context that cannot fit causes assembly to fail; optional items are excluded with explicit selection reasons. See [Context Intelligence](../../docs/architecture/context-intelligence.md) and [Context Intelligence Security](../../docs/security/context-intelligence-security.md).

## Model provider registry (A7.2)

Register the explicit provider adapter registry with:

```csharp
services.AddArchenaModelProviders();
services.AddArchenaModelProvider<HostOpenAiModelProviderAdapter>();
services.AddArchenaModelProvider<HostAnthropicModelProviderAdapter>();
services.AddArchenaModelProvider<HostGoogleModelProviderAdapter>();
```

The adapter types in this example are host/provider-specific implementations; A7.2 supplies the provider-neutral interface and registry. The registry rejects duplicate provider IDs and resolves only an explicitly requested provider. It does not select a default or silently fall back.

Provider adapters should live in separate assemblies and reference the corresponding official vendor SDK. Kernel and the shared Runtime registry must not reference vendor SDK types. Each adapter reports capabilities for the exact model target and maps native responses into normalized Kernel contracts. Tool calls remain proposals; they do not bypass A1/A2.

See [Model Provider Integration](../../docs/architecture/model-provider-integration.md) and [Model Provider Security Boundary](../../docs/security/model-provider-boundary.md).

## Governed action registration

```csharp
services.AddArchenaKernel(configuration);
services.AddArchenaSemanticRuntime();
services.AddScoped<IActionExecutionIdentityResolver, HostActionExecutionIdentityResolver>();
```

The host must register `IActionExecutionIdentityResolver`. No default identity resolver is provided, so an incomplete composition cannot execute actions. Kernel-only registration uses a deny-only fallback; `AddArchenaSemanticRuntime` replaces it with the governed gateway.

## Human approval

The host must register durable and trusted adapters before enabling action approval:

```csharp
services.AddScoped<IApprovalRequestStore, DurableApprovalRequestStore>();
services.AddScoped<IApprovalAuthorityResolver, HostApprovalAuthorityResolver>();
services.AddArchenaHumanApproval();
```

The store must implement atomic create-or-get and compare-and-set transitions, preserve decision records, and survive process restart. No in-memory production fallback exists. See [Human Approval Lifecycle](../../docs/architecture/human-approval-lifecycle.md) and [Human Approval Security Model](../../docs/security/human-approval-lifecycle.md).

## Deterministic task orchestration

The host supplies a durable `ITaskExecutionStore`, a specialist `ITaskAgentExecutor`, and an `ITaskAuthorityDecisionValidator` backed by trusted identity and authority policy:

```csharp
services.AddScoped<ITaskExecutionStore, DurableTaskExecutionStore>();
services.AddScoped<ITaskAgentExecutor, SpecialistTaskAgentExecutor>();
services.AddScoped<ITaskAuthorityDecisionValidator, HostTaskAuthorityDecisionValidator>();
services.AddScoped<ITaskOutcomeReconciliationValidator, HostTaskOutcomeReconciliationValidator>();
services.AddArchenaTaskOrchestration(options =>
{
    options.MaxConcurrentExecutions = 4;
    options.ExecutionTimeout = TimeSpan.FromMinutes(30);
    options.ExecutionLeaseDuration = TimeSpan.FromMinutes(5);
});
```

No in-memory store, permissive executor or default human-authority validator is registered. Missing host adapters fail dependency resolution. The durable store must provide atomic cross-instance claims and expected-version transitions. Its generic transition operation must reject direct transitions to `AwaitingAuthority` and `Completed`, and every generic transition out of `ReconciliationRequired`. Rejected QA evidence must be persisted atomically with `ReworkRequired`. Only dedicated QA and human disposition operations may advance those barriers.

Every task carries all six mandatory QA gates from A3. Each gate requires evidence from a registered QA Lead profile. Once all gates have accepted evidence, the task enters `AwaitingAuthority`. Completion requires a separate, host-validated human QA Authority decision. QA agent output cannot substitute for human disposition, and A2 action approval evidence is not task disposition evidence.

An expired lease before invocation may be released safely. A timeout, process loss or exception after invocation is treated as `OutcomeUnknown`; the Runtime never automatically retries an uncertain side effect. Reconciliation requires a host-validated evidence record and a dedicated atomic store operation: `SafeToRetry` returns to `Ready`, `ExecutionCompleted` advances to `AwaitingQa` (not `Completed`), and `ExecutionFailed` advances to `Failed`. The mandatory QA and human QA Authority barriers remain in force. See [Deterministic Task Orchestration](../../docs/architecture/deterministic-task-orchestration.md), [Task Orchestration Security](../../docs/security/task-orchestration-security.md), and the [architecture diagrams](../../docs/diagrams/README.md). The [Task Orchestration Test Matrix](../../docs/testing/task-orchestration-test-matrix.md) distinguishes Runtime unit coverage from the provider-backed conformance tests required of each durable store adapter.

## Fail-closed defaults

- A revocable authority is rejected by the default revocation validator until a host-backed validator is registered.
- Approval-required actions are rejected by the default approval validator until human approval and its host adapters are configured.
- The default audit sink uses structured application logging; production systems must register a durable sink appropriate to audit and retention requirements.
- Failure to record the authorization event prevents action invocation.
- Task execution requires explicit host-owned durable storage, specialist execution and human authority validation adapters.
