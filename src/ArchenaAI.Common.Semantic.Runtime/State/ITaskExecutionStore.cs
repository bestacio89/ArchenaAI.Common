namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>
/// Provider-neutral durable execution ledger. Implementations must make each claim, evidence append
/// and transition atomic across all Runtime instances, enforce expected versions, and persist before returning.
/// </summary>
public interface ITaskExecutionStore
{
    ValueTask<TaskExecutionSnapshot?> GetAsync(string taskId, CancellationToken cancellationToken);
    ValueTask<TaskExecutionSnapshot> CreateAsync(TaskExecutionSnapshot initialSnapshot, CancellationToken cancellationToken);
    ValueTask<TaskExecutionLease?> TryClaimAsync(string taskId, string owner, DateTimeOffset now, TimeSpan leaseDuration, CancellationToken cancellationToken);

    /// <summary>
    /// Applies an expected-version internal lifecycle transition. Implementations MUST reject direct
    /// transitions to AwaitingAuthority and Completed; those states are reachable only through the
    /// dedicated QA completion and human disposition operations below.
    /// </summary>
    ValueTask<TaskExecutionSnapshot?> TryTransitionAsync(TaskExecutionTransition transition, CancellationToken cancellationToken);

    /// <summary>Atomically appends one immutable QA gate evidence item and increments the snapshot version.</summary>
    ValueTask<TaskExecutionSnapshot?> TryRecordQaEvidenceAsync(string taskId, long expectedVersion, TaskQualityGateEvidence evidence, CancellationToken cancellationToken);

    /// <summary>Atomically enters AwaitingAuthority only when all six mandatory gates have accepted evidence.</summary>
    ValueTask<TaskExecutionSnapshot?> TryCompleteQaAsync(string taskId, long expectedVersion, DateTimeOffset occurredAt, CancellationToken cancellationToken);

    /// <summary>
    /// Atomically stores a validated human QA Authority decision and moves to Completed or ReworkRequired.
    /// Implementations must reject a second disposition and require evidence for all six mandatory gates.
    /// </summary>
    ValueTask<TaskExecutionSnapshot?> TryApplyHumanDispositionAsync(string taskId, long expectedVersion, TaskAuthorityDecisionEvidence decision, CancellationToken cancellationToken);

    ValueTask<TaskExecutionSnapshot?> TryMarkOutcomeUnknownAsync(string taskId, string leaseId, long expectedVersion, DateTimeOffset occurredAt, CancellationToken cancellationToken);
    ValueTask<IReadOnlyList<TaskExecutionSnapshot>> GetSchedulableAsync(int maximumCount, CancellationToken cancellationToken);
}
