namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Persisted lifecycle states for a structured task execution.</summary>
public enum TaskExecutionStatus
{
    Submitted,
    Blocked,
    Ready,
    Claimed,
    Running,
    AwaitingInput,
    AwaitingQa,
    ReworkRequired,
    AwaitingAuthority,
    CancelRequested,
    Cancelled,
    Failed,
    OutcomeUnknown,
    ReconciliationRequired,
    Completed
}
