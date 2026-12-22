# Task Orchestration Test Matrix

This matrix describes the behavioral tests added for A4 deterministic task orchestration. Tests use strict mocks at the durable-store and host-adapter boundaries so that each Runtime decision and collaborator interaction is explicit.

## Runtime unit-test coverage

| Area | Scenario | Expected invariant |
|---|---|---|
| Scheduling | Candidates share a creation timestamp | Task identifier provides a stable ordinal tie-breaker |
| Scheduling | Batch contains more candidates than the concurrency limit | No more than the configured maximum are claimed |
| Scheduling | Another Runtime instance wins a candidate claim | A failed claim is skipped; later candidates remain eligible |
| Scheduling | Invalid concurrency configuration | Validation fails before store access |
| Execution | Valid lease and matching specialist profile | Running transition precedes invocation; success advances to QA and preserves output reference |
| Execution | Lease identifier or snapshot version is stale | Execution is rejected without invoking the specialist |
| Execution | Assigned profile is absent or has a different role | Task fails closed before specialist invocation |
| Execution | Specialist throws after invocation begins | Task moves to OutcomeUnknown; no automatic retry is attempted |
| QA | Accepted evidence for one of several mandatory gates | Evidence is persisted; task remains AwaitingQa |
| QA | Final missing gate is accepted | Dedicated QA completion operation advances to AwaitingAuthority |
| QA | Evidence comes from an unregistered or non-QA Lead profile | Evidence is rejected before persistence |
| QA | QA Lead rejects a mandatory gate | Rejected evidence is appended to `RejectedQaEvidence`, active accepted evidence is cleared, historical accepted evidence is retained, and `ReworkRequired` is persisted through one atomic store operation |
| Human disposition | Trusted validator accepts a QA Authority decision | Decision is persisted through the dedicated disposition operation |
| Human disposition | Trusted validator rejects the decision | No disposition write is attempted |
| Human disposition | Trusted validator accepts a rejection decision | `ReworkRequired` is persisted and active QA evidence is cleared while history remains |
| Reconciliation | Trusted validator accepts safe-to-retry evidence | Dedicated store operation atomically persists evidence and returns task to `Ready` |
| Reconciliation | Trusted validator confirms execution completed | Task advances to `AwaitingQa`, never directly to `Completed`; evidence is appended to `ReconciliationHistory` |
| Reconciliation | Trusted validator confirms execution failed | Task advances to `Failed` |
| Reconciliation | Validator rejects evidence or evidence is incomplete | No reconciliation store write is attempted |
| Reconciliation | Generic state-machine transition is attempted from `ReconciliationRequired` | Every generic outgoing transition is rejected |

## Test execution

Run the focused Runtime tests:

```bash
dotnet test ArchenaAI.Common.Kernel.Tests/ArchenaAI.Common.Kernel.Tests.csproj \
  --configuration Release \
  --filter "FullyQualifiedName~Runtime.Scheduling|FullyQualifiedName~Runtime.Execution|FullyQualifiedName~Runtime.Orchestration"
```

Run the complete solution gate:

```bash
dotnet restore ArchenaAI.Common.slnx
dotnet build ArchenaAI.Common.slnx --configuration Release --no-restore
dotnet test ArchenaAI.Common.slnx --configuration Release --no-build --no-restore
```

## Persistence-adapter conformance boundary

These unit tests verify Runtime behavior and the calls made to `ITaskExecutionStore`; they do not prove a host's database implementation is atomic. Every host adapter still requires provider-backed conformance tests for:

- Cross-process competing claims, unique lease ownership and stale lease rejection.
- Expected-version compare-and-set under concurrent transitions.
- Atomic dependency validation, cycle rejection and readiness derivation.
- Duplicate QA evidence rejection and immutable evidence retention.
- Atomic persistence of QA completion and human disposition with their state transitions.
- Expired pre-invocation claims versus expired Running leases.
- Rejection of generic transitions into `AwaitingAuthority` and `Completed`.
- Atomic append of rejected QA evidence to a separate rejection history with `ReworkRequired`, clearing active accepted evidence while retaining historical evidence.
- Human QA Authority rejection clears active QA evidence without deleting prior evidence history.
- Append-only reconciliation history across multiple uncertain execution attempts.
- Rejection of every generic transition out of `ReconciliationRequired`.
- Atomic persistence of reconciliation evidence and outcome mapping (`Ready`, `AwaitingQa`, or `Failed`) without automatic retry.

A mock-based unit test must never be treated as evidence that these persistence guarantees hold. Production adapters must be tested against their actual database and transaction semantics.
