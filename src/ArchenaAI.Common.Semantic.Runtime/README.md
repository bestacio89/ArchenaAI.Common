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

To enable human approval, the host must also register durable and trusted adapters:

```csharp
services.AddScoped<IApprovalRequestStore, DurableApprovalRequestStore>();
services.AddScoped<IApprovalAuthorityResolver, HostApprovalAuthorityResolver>();
services.AddArchenaHumanApproval();
```

AddArchenaHumanApproval replaces the deny-only approval validator. Resolving the approval service without a durable store or trusted authority resolver fails; no in-memory production fallback exists.

## Fail-closed defaults

- A revocable authority is rejected by the default revocation validator. Register a validator backed by the host's revocation store to enable revocable authorities.
- Approval-required actions are rejected by the default approval validator until AddArchenaHumanApproval and its host adapters are configured.
- The default audit sink uses structured application logging. Production systems must register a durable sink appropriate to their audit and retention requirements.
- Failure to record the authorization event prevents action invocation.

## Approval lifecycle

The Runtime owns the lifecycle contracts and policy. The host owns the durable IApprovalRequestStore and trusted IApprovalAuthorityResolver implementation.

- Pending requests can be approved or rejected only by an authorized human other than the requester.
- Only the requester can cancel a pending request.
- Pending and approved requests expire.
- Approval evidence binds to the exact action request and authority context.
- Approved evidence is consumed with an atomic version-checked transition before invocation.
- Replayed, expired, mismatched or already-consumed evidence is denied.

The store must implement atomic create-or-get and compare-and-set transitions, preserve decision records, and survive process restart. See [Human Approval Lifecycle](../../../docs/architecture/human-approval-lifecycle.md) and [Human Approval Security Model](../../../docs/security/human-approval-lifecycle.md).

## Execution sequence

1. Validate the request and action governance metadata.
2. Resolve trusted execution identity.
3. Validate actor/token binding and token validity window.
4. Validate revocation status.
5. Evaluate the MCP profile and mandatory capability authorization.
6. If approval is required, create or retrieve a pending request when evidence is absent.
7. When evidence is supplied, recompute the request fingerprint and atomically consume the approved decision.
8. Record authorization before invocation.
9. Invoke the action once.
10. Record the outcome and return a typed result.

No implicit retry is performed after an action may have produced a side effect.

## Scope boundary

A1 established the mandatory execution gate. A2 adds the provider-neutral human approval lifecycle and durable-store contract. The host remains responsible for database schema, transaction isolation, encryption, retention, backup, access control and operational monitoring. Agent profiles, structured task contracts and deterministic multi-agent workflow state machines remain separate checkpoints.
