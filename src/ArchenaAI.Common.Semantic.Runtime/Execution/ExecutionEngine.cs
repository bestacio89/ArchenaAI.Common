using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using ArchenaAI.Common.Semantic.Runtime.Scheduling;
using ArchenaAI.Common.Semantic.Runtime.State;

namespace ArchenaAI.Common.Semantic.Runtime.Execution;

/// <summary>Executes a claimed specialist task once; uncertain outcomes are never retried automatically.</summary>
public sealed class ExecutionEngine(
    ITaskExecutionStore store,
    AgentProfileRegistry profiles,
    ITaskAgentExecutor executor,
    TaskExecutionOptions options,
    TimeProvider timeProvider)
{
    public async ValueTask<TaskExecutionSnapshot?> ExecuteAsync(TaskExecutionLease lease, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(lease);
        options.Validate();
        var snapshot = await store.GetAsync(lease.TaskId, cancellationToken).ConfigureAwait(false);
        if (snapshot is null || snapshot.Status != TaskExecutionStatus.Claimed ||
            snapshot.LeaseId != lease.LeaseId || snapshot.Version != lease.SnapshotVersion)
            return null;

        var running = await store.TryTransitionAsync(new TaskExecutionTransition(
            snapshot.TaskId, snapshot.Version, TaskExecutionStatus.Running, timeProvider.GetUtcNow(), lease.LeaseId),
            cancellationToken).ConfigureAwait(false);
        if (running is null) return null;

        if (running.Contract.AssignedAgentProfileId is null)
            return await FailBeforeInvocationAsync(running, lease, "PROFILE_NOT_ASSIGNED",
                "The task contract has no assigned specialist profile.", cancellationToken).ConfigureAwait(false);
        if (!profiles.TryGet(running.Contract.AssignedAgentProfileId, out var profile) || profile is null)
            return await FailBeforeInvocationAsync(running, lease, "PROFILE_NOT_FOUND",
                "The assigned specialist profile is not registered.", cancellationToken).ConfigureAwait(false);
        if (profile.Role != running.Contract.ResponsibleRole)
            return await FailBeforeInvocationAsync(running, lease, "PROFILE_ROLE_MISMATCH",
                "The assigned specialist profile does not match the task responsible role.", cancellationToken).ConfigureAwait(false);

        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(options.ExecutionTimeout);
        try
        {
            var result = await executor.ExecuteAsync(running.Contract, profile, timeout.Token).ConfigureAwait(false);
            if (result is null)
                return await MarkUnknownAsync(running, lease, "EXECUTOR_RETURNED_NULL",
                    "The executor returned no outcome.", CancellationToken.None).ConfigureAwait(false);
            if (result.SideEffectsMayHaveOccurred && !result.Succeeded)
                return await MarkUnknownAsync(running, lease, result.FailureCode ?? "EXECUTION_OUTCOME_UNKNOWN",
                    result.FailureReason ?? "Execution failed after a possible side effect.", CancellationToken.None).ConfigureAwait(false);

            var target = result.Succeeded ? TaskExecutionStatus.AwaitingQa : TaskExecutionStatus.Failed;
            return await store.TryTransitionAsync(new TaskExecutionTransition(
                running.TaskId, running.Version, target, timeProvider.GetUtcNow(), lease.LeaseId,
                result.FailureCode, result.FailureReason, result.OutputReference), CancellationToken.None).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return await MarkUnknownAsync(running, lease, "EXECUTION_CANCELLED_OR_TIMED_OUT",
                "Execution stopped after invocation began; the side-effect outcome requires reconciliation.",
                CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception exception)
        {
            return await MarkUnknownAsync(running, lease, "EXECUTOR_EXCEPTION",
                exception.Message, CancellationToken.None).ConfigureAwait(false);
        }
    }

    private ValueTask<TaskExecutionSnapshot?> FailBeforeInvocationAsync(
        TaskExecutionSnapshot snapshot, TaskExecutionLease lease, string code, string reason, CancellationToken cancellationToken) =>
        store.TryTransitionAsync(new TaskExecutionTransition(snapshot.TaskId, snapshot.Version,
            TaskExecutionStatus.Failed, timeProvider.GetUtcNow(), lease.LeaseId, code, reason), cancellationToken);

    private ValueTask<TaskExecutionSnapshot?> MarkUnknownAsync(
        TaskExecutionSnapshot snapshot, TaskExecutionLease lease, string code, string reason, CancellationToken cancellationToken) =>
        store.TryTransitionAsync(new TaskExecutionTransition(snapshot.TaskId, snapshot.Version,
            TaskExecutionStatus.OutcomeUnknown, timeProvider.GetUtcNow(), lease.LeaseId, code, reason), cancellationToken);
}
