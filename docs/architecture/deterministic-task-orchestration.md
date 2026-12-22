# Deterministic Task Orchestration

## Responsibility boundary

A3 task contracts and specialist profiles remain immutable, descriptive Kernel data. Runtime owns persisted execution state, claims, scheduling and execution. MCP action invocation remains exclusively behind the A1 governed action execution gateway. This orchestration layer does not call the legacy AgentRouter or Kafka fire-and-forget handlers.

## Persistence contract

The host must provide an `ITaskExecutionStore` implementation backed by durable storage. The contract requires:

- Atomic task creation with duplicate-task rejection.
- Atomic cross-process claims with unique lease identifiers and expiry.
- Compare-and-set lifecycle transitions using the expected snapshot version.
- Stable, bounded scheduling reads.
- Explicit transition to `OutcomeUnknown` after an execution lease expires or execution fails after a possible side effect.

A process-local semaphore is not a substitute for these guarantees. A production in-memory fallback is intentionally absent.

## Lifecycle

`TaskExecutionStateMachine` is the canonical transition policy. Terminal states are immutable. An expired claim may be returned to Ready only when execution has not started; an expired Running lease must be reconciled as OutcomeUnknown and must never be automatically retried.

The scheduler orders candidates by creation timestamp and task identifier, then asks the durable store to atomically claim each candidate. Concurrent Runtime instances therefore compete through the persistence adapter, not local locks.

## Execution

The execution engine validates the assigned profile and verifies that its role matches the task's responsible role before calling the host executor. The executor receives the immutable contract and profile, not an authority token. It must route every managed action through the governed gateway.

Execution is bounded by a linked cancellation token and configured timeout. A timeout or exception after invocation is treated as an uncertain outcome. The engine does not retry. The task is moved to OutcomeUnknown for explicit reconciliation.

## QA and human authority

The task contract defines six mandatory QA lifecycle gates, each requiring QA Lead participation. QA Lead agent evidence is not a binding human decision. Final disposition requires an independently authenticated human QA Authority decision. The task orchestration lifecycle must not infer that decision from agent output or reuse A2 action approval evidence as task disposition evidence.

## Host composition

The host registers `ITaskExecutionStore` and `ITaskAgentExecutor`, then calls `AddArchenaTaskOrchestration`. Registration does not supply permissive in-memory adapters. Missing host adapters fail dependency resolution.

## Operational requirements

Store adapters must enforce retention, encryption, access control, backups, optimistic concurrency and cross-instance atomicity. Lease duration must be selected against execution timeout and renewal strategy. This checkpoint does not silently introduce automatic lease renewal or side-effect retries; those require explicit protocol design and integration tests.
