namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>
/// Provider-neutral durable execution ledger. Implementations must make each claim, evidence append
/// and transition atomic across all Runtime instances, enforce expected versions, and persist before returning.
/// </summary>
public interface ITaskExecutionStore
{
    ValueTask<TaskExecutionSnapshot?> GetAsync(string taskId, CancellationToken cancellationToken);

    /// <summary>
    /// Atomically creates the task, verifies dependency references and cycles, and selects Blocked
    /// or Ready based on persisted prerequisite completion. Missing dependencies and cycles are rejected.
    /// </summary>
    ValueTask<TaskExecutionSnapshot> CreateAsync(TaskExecutionSnapshot initialSnapshot, CancellationToken cancellationToken);

    ValueTask<TaskExecutionLease?> TryClaimAsync(string taskId, string owner, DateTimeOffset now, TimeSpan leaseDuration, CancellationToken cancellationToken);

    /// <summary>
    /// Applies an expected-version internal lifecycle transition. Implementations MUST reject direct
    /// transitions to AwaitingAuthority and Completed, and MUST reject every generic transition out
    /// of ReconciliationRequired. Dedicated evidence-bearing operations below own those transitions.
    /// </summary>
    ValueTask<TaskExecutionSnapshot?> TryTransitionAsync(TaskExecutionTransition transition, CancellationToken cancellationToken);

    /// <summary>
    /// Atomically appends rejected evidence to RejectedQaEvidence, clears active QaEvidence for the
    /// next QA cycle, and transitions the task to ReworkRequired. Historical evidence is retained.
    /// </summary>
    ValueTask<TaskExecutionSnapshot?> TryRecordRejectedQaEvidenceAsync(
        string taskId,
        long expectedVersion,
        TaskQualityGateEvidence evidence,
        DateTimeOffset occurredAt,
        CancellationToken cancellationToken);

    /// <summary>Atomically appends accepted evidence to both active QaEvidence and append-only QaEvidenceHistory.</summary>
    ValueTask<TaskExecutionSnapshot?> TryRecordQaEvidenceAsync(string taskId, long expectedVersion, TaskQualityGateEvidence evidence, CancellationToken cancellationToken);
    ValueTask<TaskExecutionSnapshot?> TryCompleteQaAsync(string taskId, long expectedVersion, DateTimeOffset occurredAt, CancellationToken cancellationToken);
    /// <summary>
    /// Atomically persists the human disposition. A rejection transitions to ReworkRequired and
    /// clears active QaEvidence for a fresh QA cycle while retaining QaEvidenceHistory.
    /// </summary>
    ValueTask<TaskExecutionSnapshot?> TryApplyHumanDispositionAsync(string taskId, long expectedVersion, TaskAuthorityDecisionEvidence decision, CancellationToken cancellationToken);
    /// <summary>
    /// Atomically persists trusted reconciliation evidence on the task snapshot and resolves
    /// ReconciliationRequired. SafeToRetry maps to Ready, ExecutionCompleted maps to AwaitingQa
    /// (never Completed), and ExecutionFailed maps to Failed. Generic transitions out of
    /// ReconciliationRequired are forbidden.
    /// </summary>
    ValueTask<TaskExecutionSnapshot?> TryReconcileOutcomeAsync(
        string taskId,
        long expectedVersion,
        TaskOutcomeReconciliationEvidence evidence,
        DateTimeOffset occurredAt,
        CancellationToken cancellationToken);

    ValueTask<TaskExecutionSnapshot?> TryMarkOutcomeUnknownAsync(string taskId, string leaseId, long expectedVersion, DateTimeOffset occurredAt, CancellationToken cancellationToken);
    ValueTask<IReadOnlyList<TaskExecutionSnapshot>> GetSchedulableAsync(int maximumCount, CancellationToken cancellationToken);
}
