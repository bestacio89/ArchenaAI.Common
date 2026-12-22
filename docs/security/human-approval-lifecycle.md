# Human Approval Security Model

## Security objective

A human approval authorizes one exact proposed operation, for one requester and authority context, under one correlation ID. It is not a general permission grant and cannot be replayed for another operation.

## Trust boundaries

| Input | Trust boundary |
|---|---|
| Action name, input and arguments | Untrusted proposal until validated |
| Requester actor and authority token | Trusted host execution identity |
| Human approver and authority ID | Trusted host approval resolver |
| Approver authorization | Host policy result, not a client-supplied flag |
| Approval evidence | Typed reference supplied by trusted host state |
| Request and decision state | Durable approval ledger |
| Canonical fingerprint | Runtime implementation |

## Mandatory invariants

1. **Human-only decision:** agents and LLMs cannot approve or reject.
2. **No self-approval:** requester and approver actor IDs must differ.
3. **Explicit approver authorization:** `ApprovalPrincipal.IsAuthorizedApprover` must be true.
4. **Exact binding:** evidence must match the stored request, action, capability, requester, correlation, authority token and fingerprint.
5. **Single use:** Approved -> Consumed is an atomic compare-and-set transition.
6. **Expiry:** pending requests and approved decisions expire; expired requests cannot be consumed.
7. **Terminal decisions:** Approved and Rejected decisions are immutable; terminal requests cannot reopen.
8. **Fail closed:** missing store, identity, approver authority, evidence or validation denies execution.
9. **No implicit fallback:** production must not use an in-memory approval ledger.
10. **No untrusted evidence:** approval evidence must never be accepted from LLM arguments.

## State transition matrix

| Current state | Target state | Permitted actor / condition |
|---|---|---|
| Pending | Approved | Authorized human other than requester |
| Pending | Rejected | Authorized human other than requester |
| Pending | Cancelled | Requester |
| Pending | Expired | Runtime after request expiry |
| Approved | Consumed | Runtime after exact evidence validation and atomic claim |
| Approved | Expired | Runtime after approval expiry |
| Rejected / Cancelled / Expired / Consumed | Any | Not permitted |

The store must enforce this matrix atomically. Runtime policy checks are not a substitute for version-checked persistence transitions.

## Fingerprint canonicalization

The fingerprint includes action ID, capability ID, requester actor ID, agent ID, authority token ID, runtime profile name, governance components/layers, risk classification, approval requirement, responsibility domains, correlation ID, input and arguments. Dictionary keys and JSON object properties are sorted ordinally. Sequence order is preserved.

The default provider supports well-defined scalar values, JSON elements, string-keyed dictionaries and sequences. It rejects unknown CLR object types instead of using reflection serialization, because implicit serializer behaviour can change across versions or type metadata. Hosts that need additional types should normalize them into supported JSON values before creating the action request, or provide a separately reviewed deterministic fingerprint provider.

## Durable store requirements

A production `IApprovalRequestStore` implementation must persist request metadata, canonical payload, fingerprint, status, version and decision; enforce uniqueness for equivalent pending requests; use atomic compare-and-set transitions; prevent two consumers from claiming the same approval; preserve the original decision when a request becomes Consumed or Expired; reject invalid transitions and stale versions; and provide transaction durability appropriate to the host.

The Runtime package deliberately provides no in-memory production implementation.

## Audit and privacy

The approval ledger is authoritative for approval decisions. The generic action audit sink remains a separate event channel and is not a substitute for the decision ledger. Hosts should apply data minimization to canonical request payloads, protect sensitive argument data, define retention and access controls, and avoid logging secrets or credentials.
