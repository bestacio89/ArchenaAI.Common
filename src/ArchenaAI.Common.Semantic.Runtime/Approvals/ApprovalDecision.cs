namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>An immutable, attributable human decision attached to an approval request.</summary>
public sealed record ApprovalDecision
{
    public required string DecisionId { get; init; }
    public required string RequestId { get; init; }
    public required string ApproverActorId { get; init; }
    public required string ApproverAuthorityId { get; init; }
    public required ApprovalDecisionType Type { get; init; }
    public required DateTimeOffset DecidedAt { get; init; }
    public string? Reason { get; init; }
}
