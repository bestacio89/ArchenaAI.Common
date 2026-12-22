namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>Typed evidence referencing an approved request in the authoritative approval ledger.</summary>
public sealed record ApprovalEvidence
{
    public required string RequestId { get; init; }
    public required string DecisionId { get; init; }
    public required string RequestFingerprint { get; init; }
}
