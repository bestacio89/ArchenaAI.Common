namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>Stable outcome categories for governed action execution.</summary>
public enum ActionExecutionStatus
{
    Succeeded,
    Denied,
    ApprovalRequired,
    InvalidRequest,
    Failed
}