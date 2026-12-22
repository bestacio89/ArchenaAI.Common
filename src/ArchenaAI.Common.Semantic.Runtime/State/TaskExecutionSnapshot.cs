using ArchenaAI.Common.Semantic.Kernel.Tasks;

namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Immutable durable execution state; the task contract itself remains unchanged.</summary>
public sealed record TaskExecutionSnapshot
{
    public required string TaskId { get; init; }
    public required int ContractVersion { get; init; }
    public required string CorrelationId { get; init; }
    public required StructuredTaskContract Contract { get; init; }
    public required TaskExecutionStatus Status { get; init; }
    public required long Version { get; init; }
    public required DateTimeOffset CreatedAt { get; init; }
    public required DateTimeOffset UpdatedAt { get; init; }
    /// <summary>Accepted evidence currently satisfying mandatory QA gates for the active QA cycle.</summary>
    public IReadOnlyList<TaskQualityGateEvidence> QaEvidence { get; init; } = [];
    /// <summary>Append-only history of accepted QA evidence across rework cycles.</summary>
    public IReadOnlyList<TaskQualityGateEvidence> QaEvidenceHistory { get; init; } = [];
    /// <summary>Append-only rejected QA evidence retained independently from accepted gate evidence.</summary>
    public IReadOnlyList<TaskQualityGateEvidence> RejectedQaEvidence { get; init; } = [];
    public TaskAuthorityDecisionEvidence? HumanQaDisposition { get; init; }
    /// <summary>Append-only evidence for every explicit reconciliation attempt.</summary>
    public IReadOnlyList<TaskOutcomeReconciliationEvidence> ReconciliationHistory { get; init; } = [];
    public string? OutputReference { get; init; }
    public string? LeaseOwner { get; init; }
    public string? LeaseId { get; init; }
    public DateTimeOffset? LeaseExpiresAt { get; init; }
    public string? FailureCode { get; init; }
    public string? FailureReason { get; init; }

    public bool HasActiveLease(DateTimeOffset now) => LeaseId is not null && LeaseExpiresAt is not null && LeaseExpiresAt > now;
}
