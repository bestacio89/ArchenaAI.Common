namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>Immutable request envelope. Lifecycle state and version are advanced only by the store.</summary>
public sealed record ApprovalRequest
{
    public required string RequestId { get; init; }
    public required string ActionId { get; init; }
    public required string CapabilityId { get; init; }
    public required string RequesterActorId { get; init; }
    public required string CorrelationId { get; init; }
    public required string AuthorityTokenId { get; init; }
    public required string RequestFingerprint { get; init; }
    public required string CanonicalRequest { get; init; }
    public required DateTimeOffset RequestedAt { get; init; }
    public required DateTimeOffset ExpiresAt { get; init; }
    public required ApprovalRequestStatus Status { get; init; }
    public required long Version { get; init; }
    public ApprovalDecision? Decision { get; init; }
}
