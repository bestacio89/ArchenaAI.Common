# Action Execution Security Model

## Security invariant

No action proposed through an ArchenaAI planner, orchestrator or registry API may produce a side effect unless the Semantic Runtime has authorized the exact registered action under trusted execution identity.

The LLM is not an authority source.

## Trusted and untrusted data

| Data | Trust source |
|---|---|
| Action name and arguments | LLM proposal; untrusted until validated |
| Correlation ID | Framework execution context |
| Actor ID | Authenticated host identity |
| Agent ID | Host-managed agent execution context |
| Authority token | Host authority provider |
| Runtime profile | Host policy/configuration |
| Approval evidence | Trusted approval subsystem |
| Action governance metadata | Registered action implementation |

The planner request intentionally excludes actor ID, authority token, profile and approval evidence.

## Mandatory checks

- Action exists and implements IGovernedAction.
- Governance metadata is complete and action ID matches the registered name.
- A trusted actor, authority token and runtime profile are resolved.
- Actor ID matches IAuthorityToken.IssuedTo.
- Token issue time is not in the future and expiry is in the future.
- Revocation status is established.
- The runtime profile allows the capability.
- Exactly one mandatory AEG-SEC-AUTH001 evaluator is registered and approves the grant.
- Required approval evidence is validated.
- The authorization audit event is recorded before invocation.

The tribunal always evaluates the mandatory authority rule regardless of EnabledRuleIds. Missing or duplicate mandatory evaluators fail closed.

## Revocation

The Revocable property indicates whether a token can be revoked; it does not reveal whether the token has been revoked. Until a host supplies a revocation validator backed by an authoritative store, the default validator rejects revocable tokens.

## Human approval

An action or capability may require human approval. A1 defines and enforces the validation boundary, but does not create approval decisions or issue evidence. The default validator denies every approval-required action. A2 will provide authority-owner resolution, approval requests, decisions, expiry and durable evidence.

## Audit behaviour

The gateway records authorization before invocation. If that write fails, no side effect is started.

It then records completion or failure. A post-execution audit failure cannot undo an already completed action; the result reports Succeeded with AuditRecorded = false and a specific error code.

The default logging sink is not immutable and does not provide regulated retention. Production hosts must provide a durable audit sink.

## Failure semantics

- Denial and approval-required are explicit result statuses.
- Cancellation propagates.
- Action exceptions become explicit failed results.
- The gateway invokes an action at most once.
- No automatic retry occurs after an ambiguous side effect.
- A failed or missing security dependency never enables fallback execution.

## Scope

The gateway governs ArchenaAI-managed invocation paths. It cannot prevent arbitrary application code from directly invoking an action object it already owns. Hosts must keep action implementations behind appropriate application boundaries and must not expose raw action instances to untrusted callers.
