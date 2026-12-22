namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Expected-version transition command for the durable task state machine.</summary>
public sealed record TaskExecutionTransition(
    string TaskId,
    long ExpectedVersion,
    TaskExecutionStatus TargetStatus,
    DateTimeOffset OccurredAt,
    string? LeaseId = null,
    string? FailureCode = null,
    string? FailureReason = null,
    string? OutputReference = null);
