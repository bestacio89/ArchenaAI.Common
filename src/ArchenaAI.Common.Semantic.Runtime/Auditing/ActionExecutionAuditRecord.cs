using ArchenaAI.Common.Semantic.Kernel.Actions;

namespace ArchenaAI.Common.Semantic.Runtime.Auditing;

/// <summary>Structured audit event for a governed action execution attempt.</summary>
public sealed record ActionExecutionAuditRecord
{
    public required string ActionName { get; init; }
    public required string CorrelationId { get; init; }
    public required string EventName { get; init; }
    public required DateTimeOffset OccurredAt { get; init; }
    public string? ActorId { get; init; }
    public string? AgentId { get; init; }
    public string? AuthorityTokenId { get; init; }
    public string? RuntimeProfileName { get; init; }
    public string? CapabilityId { get; init; }
    public bool ApprovalEvidencePresent { get; init; }
    public string? ApprovalRequestId { get; init; }
    public string? ApprovalDecisionId { get; init; }
    public ActionExecutionStatus? Status { get; init; }
    public string? Detail { get; init; }
}