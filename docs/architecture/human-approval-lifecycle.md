# Human Approval Lifecycle (A2)

## Purpose and boundary

A2 implements human approval as a Runtime-owned governance lifecycle. The Kernel remains unaware of MCP and approval persistence. The Semantic Runtime coordinates action proposals, trusted identity, the approval service and the action execution gateway.

The approval ledger is a host-provided durable adapter. ArchenaAI defines the contracts and lifecycle rules; it does not select a database or introduce a database-provider dependency.

## Components

| Component | Responsibility |
|---|---|
| `IHumanApprovalService` | Request, inspect, approve, reject, cancel, issue evidence and consume approval |
| `IApprovalRequestStore` | Durable request/decision ledger with atomic version-checked transitions |
| `IApprovalAuthorityResolver` | Resolve authenticated human approver identity and decision authority |
| `IApprovalRequestFingerprintProvider` | Canonicalize and fingerprint the exact proposed operation |
| `IActionApprovalEvidenceValidator` | Integrate approval creation/consumption with governed execution |
| `GovernedActionExecutionGateway` | Deny invocation until approval has been atomically consumed |

The host must implement `IApprovalRequestStore` and `IApprovalAuthorityResolver`. No in-memory production fallback is registered. `AddArchenaHumanApproval()` replaces the deny-only validator only when the host has configured those dependencies.

## Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Pending: Request created
    Pending --> Approved: Authorized human approves
    Pending --> Rejected: Authorized human rejects
    Pending --> Cancelled: Requester cancels
    Pending --> Expired: Request TTL elapsed
    Approved --> Consumed: Gateway atomically claims evidence
    Approved --> Expired: Approval TTL elapsed
    Rejected --> [*]
    Cancelled --> [*]
    Expired --> [*]
    Consumed --> [*]
```

Decisions are terminal. An approval or rejection cannot be overwritten. An approved request can only be consumed once or expire. A changed operation requires a new request and a new decision.

## Execution and approval sequence

```mermaid
sequenceDiagram
    autonumber
    participant Agent as Agent / Planner
    participant Gateway as Governed Gateway
    participant Identity as Host Identity Resolver
    participant Approval as Human Approval Service
    participant Store as Durable Approval Store
    participant Human as Authorized Human
    participant Action as Governed Action
    Agent->>Gateway: ActionExecutionRequest
    Gateway->>Identity: Resolve trusted execution identity
    Identity-->>Gateway: Actor, authority, profile, optional evidence
    Gateway->>Gateway: Validate authority and MCP policy
    Gateway->>Approval: Validate request-bound approval
    alt No evidence supplied
        Approval->>Store: CreateOrGetPending(fingerprint, requester, correlation)
        Store-->>Approval: Pending request
        Approval-->>Gateway: HUMAN_APPROVAL_REQUIRED + request ID
        Gateway-->>Agent: ApprovalRequired (no invocation)
        Human->>Approval: Approve(request ID, reason)
        Note over Human,Store: Decision is immutable and attributable
    else Evidence supplied
        Approval->>Store: Load and verify decision + exact fingerprint
        Approval->>Store: CAS Approved -> Consumed
        Store-->>Approval: Atomic claim result
        Approval-->>Gateway: Consumed or denial
        alt Claim succeeded
            Gateway->>Action: Invoke exactly once
            Action-->>Gateway: Outcome
        else Claim failed
            Gateway-->>Agent: Denied (no invocation)
        end
    end
```

## Exact request binding

The fingerprint covers stable action ID and capability ID, authenticated requester actor ID and agent ID, authority token ID and runtime profile name, governance origin/target components and layers, risk classification, approval requirement, sorted responsibility domains, correlation ID, exact input string and canonicalized argument values.

Argument dictionary keys and JSON object properties are sorted ordinally. Array order is preserved. Supported values are JSON values, strings, booleans, numeric primitives, GUIDs, date/time values, dictionaries and sequences. Unknown CLR object types are rejected; they are not serialized through reflection as an implicit fallback.

The approval request stores the canonical payload and SHA-256 fingerprint. The gateway recomputes the fingerprint at execution time and requires exact equality before consumption.

## Atomicity and replay protection

The store contract requires atomic create-or-get for equivalent pending requests, version-checked compare-and-set transitions, exactly one successful Approved -> Consumed transition, immutable decision identity and contents, durable storage across process restart, and no transition from a terminal state back to Pending.

A store adapter that cannot provide these guarantees is not a valid production implementation.

## Authority rules

Only a human principal resolved by the host can decide. The host resolver supplies an authenticated actor ID, authority ID and explicit approver authorization. The requester cannot approve or reject their own request. Only the requester can cancel a pending request. Missing identity, missing authority or missing approver authorization denies the operation. Approval evidence is typed and obtained from trusted host context, never from LLM-generated action arguments.

## Registration

```csharp
services.AddArchenaKernel(configuration);
services.AddArchenaSemanticRuntime();
services.AddScoped<IApprovalRequestStore, DurableApprovalRequestStore>();
services.AddScoped<IApprovalAuthorityResolver, HostApprovalAuthorityResolver>();
services.AddArchenaHumanApproval();
services.AddScoped<IActionExecutionIdentityResolver, HostActionExecutionIdentityResolver>();
```

The host identity resolver must retrieve `ApprovalEvidence` from trusted request/session state after the approval service has issued it. Do not deserialize evidence from an untrusted LLM payload.

## Scope boundary

A2 supplies provider-neutral contracts and lifecycle enforcement. Database schema, transaction isolation, encryption-at-rest, retention, backup, access control and operational monitoring belong to the host's durable store adapter and deployment governance.
