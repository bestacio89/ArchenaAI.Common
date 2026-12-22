using ArchenaAI.Common.Semantic.Kernel.Tasks;

namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Host-authenticated human QA Authority disposition; never produced by an AI agent.</summary>
public sealed record TaskAuthorityDecisionEvidence
{
    public required string DecisionId { get; init; }
    public required string TaskId { get; init; }
    public required string HumanActorId { get; init; }
    public required string AuthorityId { get; init; }
    public required HumanAuthorityRole AuthorityRole { get; init; }
    public required bool Approved { get; init; }
    public required string Reason { get; init; }
    public required DateTimeOffset DecidedAt { get; init; }
}
