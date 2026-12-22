using ArchenaAI.Common.Semantic.Kernel.Tasks;
using ArchenaAI.Common.Semantic.Runtime.State;

namespace ArchenaAI.Common.Semantic.Runtime.Orchestration;

/// <summary>Submits immutable task contracts to the durable Runtime lifecycle.</summary>
public sealed class RuntimeOrchestrator(ITaskExecutionStore store, TimeProvider timeProvider)
{
    public async ValueTask<TaskExecutionSnapshot> SubmitAsync(
        StructuredTaskContract contract,
        bool dependenciesSatisfied,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(contract);
        var now = timeProvider.GetUtcNow();
        var initial = new TaskExecutionSnapshot
        {
            TaskId = contract.Id,
            ContractVersion = contract.Version,
            CorrelationId = contract.CorrelationId,
            Contract = contract,
            Status = dependenciesSatisfied ? TaskExecutionStatus.Ready : TaskExecutionStatus.Blocked,
            Version = 0,
            CreatedAt = now,
            UpdatedAt = now
        };
        return await store.CreateAsync(initial, cancellationToken).ConfigureAwait(false);
    }

    public async ValueTask<TaskExecutionSnapshot?> TransitionAsync(
        string taskId,
        long expectedVersion,
        TaskExecutionStatus target,
        string? leaseId,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(taskId);
        var current = await store.GetAsync(taskId, cancellationToken).ConfigureAwait(false);
        if (current is null || current.Version != expectedVersion) return null;
        TaskExecutionStateMachine.EnsureTransition(current.Status, target);
        return await store.TryTransitionAsync(new TaskExecutionTransition(
            taskId, expectedVersion, target, timeProvider.GetUtcNow(), leaseId), cancellationToken).ConfigureAwait(false);
    }
}
