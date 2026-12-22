# Governed Action Execution Architecture

## Purpose

The Semantic Runtime closes the gap between the Kernel action registry and MCP governance. Every action invocation initiated through ArchenaAI framework APIs must pass through a single governed execution gateway.

The LLM is an untrusted proposer. It can name an action and provide arguments, but it cannot supply trusted actor identity, authority, runtime profile or approval evidence.

## Dependency direction

```text
Semantic Kernel  ─────────┐
                          ├── Semantic Runtime ── MCP Governance
Host identity / approval ┘
```

- Kernel owns action contracts, descriptors, registry and planner.
- MCP owns capabilities, authority contracts, runtime profiles and policy evaluation.
- Runtime references both and implements the governed execution gateway.
- Kernel must not reference MCP.
- Kernel-only composition registers a deny-only gateway. AddArchenaSemanticRuntime replaces it with the governed implementation; this preserves service-provider compatibility without enabling ungoverned actions.

## Execution sequence

1. Validate request and registered action metadata.
2. Resolve trusted execution identity.
3. Verify actor identity matches the authority token's IssuedTo.
4. Verify token issue and expiration timestamps.
5. Validate revocation status.
6. Evaluate profile capability allow-list and mandatory MCP authority policy.
7. If approval is required and evidence is absent, create or retrieve a pending approval request and return ApprovalRequired with its request ID. Do not invoke the action.
8. If evidence is supplied, recompute the canonical fingerprint, validate the immutable decision and atomically transition Approved -> Consumed.
9. Record the authorization event before executing.
10. Invoke the action exactly once.
11. Record the outcome and return a typed result.

Any failed or unresolved security check prevents invocation. If the pre-execution audit write fails, the action is not started. If the final audit write fails after a successful side effect, the result remains successful with AuditRecorded = false; callers must not blindly retry it.

## Human approval boundary

A2 adds a provider-neutral Runtime approval service and durable ledger contract. Human approvers are resolved by a host-provided authority resolver. The requester cannot approve or reject their own request. Approval evidence is typed, bound to the exact action request and consumed once.

The host provides IApprovalRequestStore with atomic version-checked transitions and durable persistence. No database provider or in-memory production store is bundled into Runtime. See [Human Approval Lifecycle](human-approval-lifecycle.md) and [Human Approval Security Model](../security/human-approval-lifecycle.md).

## Composition

```csharp
services.AddArchenaKernel(configuration);
services.AddArchenaSemanticRuntime();
services.AddScoped<IActionExecutionIdentityResolver, HostActionExecutionIdentityResolver>();

services.AddScoped<IApprovalRequestStore, DurableApprovalRequestStore>();
services.AddScoped<IApprovalAuthorityResolver, HostApprovalAuthorityResolver>();
services.AddArchenaHumanApproval();
```

The host identity resolver must resolve actor, authority, runtime profile and any approval evidence from authenticated execution context. It must never trust these values from action arguments or LLM output.

## Security and audit notes

The approval ledger is authoritative for human decisions. The generic action audit sink records execution events but is not a substitute for the decision ledger. The default logging audit sink is not immutable and does not provide regulated retention; production hosts must provide appropriate durable implementations.

The execution permit protects framework-managed invocation paths. It is not a sandbox against application code that directly invokes an action instance it already owns; host application boundaries and action implementation visibility remain part of the security model.
