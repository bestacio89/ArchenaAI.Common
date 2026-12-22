# Deterministic Task Orchestration

## Responsibility boundary

A3 task contracts and specialist profiles remain immutable, descriptive Kernel data. Runtime owns persisted execution state, claims, scheduling, execution and QA lifecycle barriers. MCP action invocation remains exclusively behind the A1 governed action execution gateway. This orchestration layer does not call legacy AgentRouter or Kafka fire-and-forget handlers.

## Persistence contract

The host must provide an `ITaskExecutionStore` implementation backed by durable storage. The contract requires atomic task creation, cross-process claims with unique lease identifiers, compare-and-set transitions, append-only accepted and rejected QA evidence histories (kept separate), rejected-evidence persistence with its rework transition, human disposition persistence, evidence-backed outcome reconciliation, and bounded stable-ordered scheduling reads. Implementations must reject direct generic transitions to `AwaitingAuthority` and `Completed`, and every generic transition out of `ReconciliationRequired`; only dedicated operations may advance those barriers.

A process-local semaphore is not a substitute for these guarantees. A production in-memory fallback is intentionally absent.

## Lifecycle and scheduling

`TaskExecutionStateMachine` is the canonical transition policy. Terminal states are immutable. The scheduler orders candidates by creation timestamp and task identifier, then asks the durable store to atomically claim each candidate. Concurrent Runtime instances compete through persistence, not local locks.

An expired claim may return to `Ready` only when execution has not started. An expired Running lease must be reconciled as `OutcomeUnknown` and must never be automatically retried. `ReconciliationRequired` has no generic outgoing state-machine edges. The host must register an `ITaskOutcomeReconciliationValidator`; the Runtime validates attributed evidence and calls the dedicated atomic `TryReconcileOutcomeAsync` operation. `SafeToRetry` maps to `Ready`; `ExecutionCompleted` maps to `AwaitingQa` (never directly to `Completed`); `ExecutionFailed` maps to `Failed`. Evidence and state transition must be persisted atomically under the expected version.

## Specialist execution

The execution engine validates the assigned profile and verifies that its role matches the task's responsible role before calling the host executor. The executor receives the immutable contract and profile, not an authority token. It must route every managed action through the A1 governed gateway.

Execution is bounded by a linked cancellation token and configured timeout. A timeout or exception after invocation is treated as an uncertain outcome. The engine does not retry.

## QA and human authority barriers

All six A3 gates are mandatory. Each gate requires accepted evidence from a registered QA Lead profile. Rejected QA evidence is appended to the separate `RejectedQaEvidence` history atomically with the transition to `ReworkRequired`; it must never be discarded or counted as accepted gate evidence. Accepted evidence for the current QA cycle remains in `QaEvidence`, while `QaEvidenceHistory` retains accepted evidence from prior cycles. Any rework transition clears active `QaEvidence` but preserves both histories, forcing a fresh QA cycle without deleting audit records. Reconciliation records are likewise append-only in `ReconciliationHistory`, so a later uncertain retry cannot overwrite earlier reconciliation evidence.

After every mandatory gate has accepted evidence, the task moves to AwaitingAuthority. Final disposition requires an independently authenticated human QA Authority decision validated by a host-supplied `ITaskAuthorityDecisionValidator`. The durable store must atomically persist that decision and move the task to `Completed` or `ReworkRequired`. A rejected human disposition clears active `QaEvidence` for the next QA cycle while retaining `QaEvidenceHistory`. AI output cannot approve its own QA result.

Task-level QA authority evidence is distinct from A2 action approval evidence. A2 must not be reused as task disposition.

## Host composition

The host registers `ITaskExecutionStore`, `ITaskAgentExecutor`, `ITaskAuthorityDecisionValidator` and `ITaskOutcomeReconciliationValidator`, then calls `AddArchenaTaskOrchestration`. Registration does not supply permissive in-memory adapters.

## Operational requirements

Store adapters must enforce retention, encryption, access control, backups, optimistic concurrency and cross-instance atomicity. Lease duration must be selected against execution timeout and renewal strategy. This checkpoint does not introduce automatic lease renewal or side-effect retries; those require explicit protocol design and integration tests.
