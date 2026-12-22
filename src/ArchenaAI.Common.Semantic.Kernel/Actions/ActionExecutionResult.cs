namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>Result returned by the governed action execution boundary.</summary>
public sealed record ActionExecutionResult
{
    public required ActionExecutionStatus Status { get; init; }
    public string? ActionName { get; init; }
    public string? CorrelationId { get; init; }
    public object? Output { get; init; }
    public string? ErrorCode { get; init; }
    public string? ErrorMessage { get; init; }
    public string? ApprovalRequestId { get; init; }
    public bool AuditRecorded { get; init; } = true;
    public bool Succeeded => Status == ActionExecutionStatus.Succeeded;
}
