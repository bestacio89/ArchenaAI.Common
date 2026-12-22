# ArchenaAI Semantic Kernel

The Semantic Kernel provides framework-independent contracts and primitives used by ArchenaAI skills, pipelines and agent reasoning.

## Responsibilities

- Typed skill registration and execution.
- Composable pipeline behaviors.
- LLM connector contracts.
- Action descriptors and action registration.
- Governed action request/result contracts.
- Memory integration points and semantic orchestration primitives.

The Kernel does not reference the MCP project. It declares IActionExecutionGateway; the Semantic Runtime implements that gateway and connects it to MCP governance. Kernel-only registration supplies a deny-only fallback so existing service providers remain valid without enabling action execution. AddArchenaSemanticRuntime replaces that fallback with the governed implementation.

## Action execution boundary

The LLM action planner parses an action proposal and submits an ActionExecutionRequest to IActionExecutionGateway. It never resolves an IAction or invokes an action itself.

An executable action must implement IGovernedAction and provide an ActionGovernanceDescriptor containing:
- Action and capability identifiers.
- Origin and target components.
- Origin and target architectural layers.
- Responsibility domains.
- Whether human approval is required.
- A risk classification.

The registry exposes descriptors for discovery. Invocation requires a permit created by the Semantic Runtime after authorization. Legacy IAction implementations may remain registered for discovery, but the governed gateway rejects them until governance metadata is supplied.

## Composition

```csharp
services.AddArchenaKernel(configuration);
services.AddArchenaSemanticRuntime();
services.AddScoped<IActionExecutionIdentityResolver, HostActionExecutionIdentityResolver>();
```

The identity resolver is a host responsibility. It must use authenticated request or agent execution state and must never trust actor identifiers, authority tokens, runtime profiles or approval decisions supplied by LLM output.

## Execution result semantics

ActionExecutionResult distinguishes:
- Succeeded
- Denied
- ApprovalRequired
- InvalidRequest
- Failed

A successful action whose final audit write fails remains marked as executed, with AuditRecorded = false and a specific audit error. This avoids implying that an already completed side effect did not happen.

## Documentation

See [governed action execution](../../docs/architecture/governed-action-execution.md) and [action authoring](../../docs/development/action-authoring.md).
