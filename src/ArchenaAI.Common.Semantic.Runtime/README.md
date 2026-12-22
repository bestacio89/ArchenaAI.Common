# ArchenaAI Semantic Runtime

The Semantic Runtime is the integration and execution boundary between the Kernel's action contracts and MCP governance.

## Responsibilities

- Resolve trusted actor, authority and runtime profile through a host-supplied identity resolver.
- Validate authority issue/expiry windows and revocation status.
- Adapt Kernel action metadata to MCP runtime action descriptors.
- Invoke the MCP tribunal with mandatory capability authorization.
- Enforce approval requirements before side effects.
- Issue the internal execution permit required by the Kernel action registry.
- Emit structured authorization and execution audit events.

## Dependency direction

```
Semantic Kernel  ─────┐
                     ├── Semantic Runtime
MCP Governance  ─────┘
```

Kernel remains independent of MCP. Runtime references both projects and implements IActionExecutionGateway.

## Registration

```csharp
services.AddArchenaKernel(configuration);
services.AddArchenaSemanticRuntime();
services.AddScoped<IActionExecutionIdentityResolver, HostActionExecutionIdentityResolver>();
```

The host must register IActionExecutionIdentityResolver. No default identity resolver is provided, so an incomplete composition cannot execute actions. Kernel-only registration uses a deny-only fallback; AddArchenaSemanticRuntime replaces it with the governed gateway.

## Fail-closed defaults

- A revocable authority is rejected by the default revocation validator. Register a validator backed by the host's revocation store to enable revocable authorities.
- Approval-required actions are rejected by the default approval validator. A2 will supply the approval request, decision and evidence lifecycle.
- The default audit sink uses structured application logging. Production systems must register a durable sink appropriate to their audit and retention requirements.
- Failure to record the authorization event prevents action invocation.

## Execution sequence

1. Validate the request and action governance metadata.
2. Resolve trusted execution identity.
3. Validate actor/token binding and token validity window.
4. Validate revocation status.
5. Evaluate the MCP profile and mandatory capability authorization.
6. Validate human approval when required.
7. Record authorization before invocation.
8. Invoke the action once.
9. Record the outcome and return a typed result.

No implicit retry is performed after an action may have produced a side effect.

## Scope boundary

A1 establishes the mandatory execution gate. It does not implement the complete human approval lifecycle, agent delegation, cumulative workflow budgets, distributed execution state machine or durable decision ledger. Those remain separate checkpoints.
