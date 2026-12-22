namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>Human identity resolved from trusted host authentication and approval policy.</summary>
public sealed record ApprovalPrincipal
{
    public required string ActorId { get; init; }
    public required string AuthorityId { get; init; }
    public required bool IsAuthorizedApprover { get; init; }
}
