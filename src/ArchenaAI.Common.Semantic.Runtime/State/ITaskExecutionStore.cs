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
    ValueTask<TaskExecutionSnapshot?> TryTransitionAsync(TaskExecutionTransition transition, CancellationToken cancellationToken);
    ValueTask<TaskExecutionSnapshot?> TryRecordQaEvidenceAsync(string taskId, long expectedVersion, TaskQualityGateEvidence evidence, CancellationToken cancellationToken);
    ValueTask<TaskExecutionSnapshot?> TryApplyHumanDispositionAsync(string taskId, long expectedVersion, TaskAuthorityDecisionEvidence decision, CancellationToken cancellationToken);
    ValueTask<TaskExecutionSnapshot?> TryMarkOutcomeUnknownAsync(string taskId, string leaseId, long expectedVersion, DateTimeOffset occurredAt, CancellationToken cancellationToken);
    ValueTask<IReadOnlyList<TaskExecutionSnapshot>> GetSchedulableAsync(int maximumCount, CancellationToken cancellationToken);
}
