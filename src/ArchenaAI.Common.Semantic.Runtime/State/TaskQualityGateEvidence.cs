using ArchenaAI.Common.Semantic.Kernel.Tasks;

namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>QA Lead agent evidence for one mandatory task lifecycle gate.</summary>
public sealed record TaskQualityGateEvidence
{
    public required string EvidenceId { get; init; }
    public required string TaskId { get; init; }
    public required TaskQualityGate Gate { get; init; }
    public required string QaAgentProfileId { get; init; }
    public required bool Accepted { get; init; }
    public required string ArtifactReference { get; init; }
    public required DateTimeOffset RecordedAt { get; init; }
}
