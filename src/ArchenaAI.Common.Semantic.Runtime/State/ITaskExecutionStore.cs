namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>
/// Provider-neutral durable execution ledger. Implementations must make each claim and transition
/// atomic across all Runtime instances, enforce expected versions, and persist before returning.
/// </summary>
public interface ITaskExecutionStore
{
    ValueTask<TaskExecutionSnapshot?> GetAsync(string taskId, CancellationToken cancellationToken);

    ValueTask<TaskExecutionSnapshot> CreateAsync(
        TaskExecutionSnapshot initialSnapshot,
        CancellationToken cancellationToken);

    /// <summary>Atomically claims one eligible task and returns null when no claim is available.</summary>
    ValueTask<TaskExecutionLease?> TryClaimAsync(
        string taskId,
        string owner,
        DateTimeOffset now,
        TimeSpan leaseDuration,
        CancellationToken cancellationToken);

    /// <summary>Atomically applies a legal transition only when the persisted version matches.</summary>
    ValueTask<TaskExecutionSnapshot?> TryTransitionAsync(
        TaskExecutionTransition transition,
        CancellationToken cancellationToken);

    /// <summary>
    /// Atomically marks an expired running lease as OutcomeUnknown. Implementations must not
    /// return the task to Ready because a side effect may already have occurred.
    /// </summary>
    ValueTask<TaskExecutionSnapshot?> TryMarkOutcomeUnknownAsync(
        string taskId,
        string leaseId,
        long expectedVersion,
        DateTimeOffset occurredAt,
        CancellationToken cancellationToken);

    /// <summary>Returns a bounded, stable-ordered page of tasks eligible for scheduling.</summary>
    ValueTask<IReadOnlyList<TaskExecutionSnapshot>> GetSchedulableAsync(
        int maximumCount,
        CancellationToken cancellationToken);
}
