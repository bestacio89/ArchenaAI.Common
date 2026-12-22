# Task Orchestration Security Model

## Authority separation

- A structured task contract describes requested work; it does not grant capabilities.
- An agent profile describes responsibility; it does not authenticate an agent or grant tool access.
- The host executor is an adapter, not an alternate action gateway.
- All ArchenaAI-managed side effects must pass through the A1 governed execution gateway.
- QA Lead agent evidence is required for every mandatory gate but cannot issue the binding human QA Authority disposition.
- A2 action approval evidence is not valid task disposition evidence.

## Fail-closed execution

The Runtime rejects unassigned profiles, missing profiles and role mismatches before invoking the executor. The host must register trusted persistence, executor and human-authority validation adapters. No in-memory production store or permissive executor is registered by default.

## Concurrency and replay

Claims and transitions are required to be atomic in the durable store and use expected snapshot versions. Lease identifiers bind subsequent transitions to the claim. A stale version, stale lease or duplicate claim must fail without mutation. QA evidence history is append-only. Active accepted evidence is cleared atomically on rework; rejected evidence is retained separately and persisted atomically with `ReworkRequired`. A later QA cycle must not inherit active signoff from a prior rejected cycle. Human disposition is single-use and persisted atomically with the terminal/rework transition.

Generic store transitions must not advance tasks into `AwaitingAuthority` or `Completed`. Those states require the dedicated QA evidence and human disposition operations. Generic transitions out of `ReconciliationRequired` are forbidden; only an atomic evidence-backed reconciliation operation may resolve that state.

## Uncertain outcomes

A timeout, process loss or exception after invocation does not prove that no side effect occurred. The Runtime records `OutcomeUnknown` and requires reconciliation. It must not reset such work to `Ready` or automatically retry it. Reconciliation evidence must be validated by a host-owned `ITaskOutcomeReconciliationValidator` and committed with the state transition through one expected-version store operation. The only permitted outcomes are `SafeToRetry` → `Ready`, `ExecutionCompleted` → `AwaitingQa`, and `ExecutionFailed` → `Failed`. Reconciled execution cannot bypass QA or human QA Authority disposition.

## Human QA authority

All six QA gates remain mandatory under the A3 contract. QA Lead evidence is necessary but does not replace the human QA Authority decision required for final disposition. The host validator must authenticate the human principal and confirm the QA Authority role from trusted sources; task payload fields alone are not proof of authority.
