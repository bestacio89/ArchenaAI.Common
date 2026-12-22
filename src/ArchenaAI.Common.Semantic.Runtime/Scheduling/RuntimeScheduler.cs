using ArchenaAI.Common.Semantic.Runtime.State;

namespace ArchenaAI.Common.Semantic.Runtime.Scheduling;

/// <summary>Deterministic bounded scheduler backed by an atomic durable claim operation.</summary>
public sealed class RuntimeScheduler(
    ITaskExecutionStore store,
    TaskExecutionOptions options,
    TimeProvider timeProvider)
{
    public async ValueTask<IReadOnlyList<TaskExecutionLease>> ClaimBatchAsync(
        string owner,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(owner);
        options.Validate();
        var candidates = await store.GetSchedulableAsync(options.SchedulingBatchSize, cancellationToken).ConfigureAwait(false);
        var leases = new List<TaskExecutionLease>(Math.Min(candidates.Count, options.MaxConcurrentExecutions));
        foreach (var candidate in candidates.OrderBy(x => x.CreatedAt).ThenBy(x => x.TaskId, StringComparer.Ordinal))
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (leases.Count >= options.MaxConcurrentExecutions) break;
            var lease = await store.TryClaimAsync(candidate.TaskId, owner, timeProvider.GetUtcNow(),
                options.ExecutionLeaseDuration, cancellationToken).ConfigureAwait(false);
            if (lease is not null) leases.Add(lease);
        }
        return leases;
    }
}
