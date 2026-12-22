namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Central legal-transition policy shared by all Runtime orchestration components.</summary>
public static class TaskExecutionStateMachine
{
    private static readonly IReadOnlyDictionary<TaskExecutionStatus, HashSet<TaskExecutionStatus>> Allowed =
        new Dictionary<TaskExecutionStatus, HashSet<TaskExecutionStatus>>
        {
            [TaskExecutionStatus.Submitted] = [TaskExecutionStatus.Blocked, TaskExecutionStatus.Ready, TaskExecutionStatus.Cancelled],
            [TaskExecutionStatus.Blocked] = [TaskExecutionStatus.Ready, TaskExecutionStatus.Cancelled],
            [TaskExecutionStatus.Ready] = [TaskExecutionStatus.Claimed, TaskExecutionStatus.Cancelled],
            [TaskExecutionStatus.Claimed] = [TaskExecutionStatus.Running, TaskExecutionStatus.Ready, TaskExecutionStatus.Cancelled],
            [TaskExecutionStatus.Running] = [TaskExecutionStatus.AwaitingInput, TaskExecutionStatus.AwaitingQa, TaskExecutionStatus.Failed, TaskExecutionStatus.OutcomeUnknown, TaskExecutionStatus.CancelRequested],
            [TaskExecutionStatus.AwaitingInput] = [TaskExecutionStatus.Ready, TaskExecutionStatus.Cancelled],
            [TaskExecutionStatus.AwaitingQa] = [TaskExecutionStatus.ReworkRequired, TaskExecutionStatus.AwaitingAuthority, TaskExecutionStatus.Failed],
            [TaskExecutionStatus.ReworkRequired] = [TaskExecutionStatus.Ready, TaskExecutionStatus.Cancelled],
            [TaskExecutionStatus.AwaitingAuthority] = [TaskExecutionStatus.Completed, TaskExecutionStatus.ReworkRequired, TaskExecutionStatus.Failed],
            [TaskExecutionStatus.CancelRequested] = [TaskExecutionStatus.Cancelled, TaskExecutionStatus.OutcomeUnknown],
            [TaskExecutionStatus.OutcomeUnknown] = [TaskExecutionStatus.ReconciliationRequired],
            [TaskExecutionStatus.ReconciliationRequired] = [TaskExecutionStatus.Ready, TaskExecutionStatus.Completed, TaskExecutionStatus.Failed]
        };

    public static bool CanTransition(TaskExecutionStatus current, TaskExecutionStatus target) =>
        Allowed.TryGetValue(current, out var targets) && targets.Contains(target);

    public static void EnsureTransition(TaskExecutionStatus current, TaskExecutionStatus target)
    {
        if (!CanTransition(current, target))
            throw new InvalidOperationException($"Task execution cannot transition from {current} to {target}.");
    }

    public static bool IsTerminal(TaskExecutionStatus status) =>
        status is TaskExecutionStatus.Cancelled or TaskExecutionStatus.Failed or TaskExecutionStatus.Completed;
}
