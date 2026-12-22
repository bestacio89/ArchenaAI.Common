namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

public sealed record ApprovalValidationResult
{
    public required bool IsApprovedAndConsumed { get; init; }
    public string? ApprovalRequestId { get; init; }
    public string? ErrorCode { get; init; }
    public string? ErrorMessage { get; init; }
}
