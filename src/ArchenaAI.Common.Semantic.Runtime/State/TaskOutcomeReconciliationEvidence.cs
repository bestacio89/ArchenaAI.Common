namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Immutable host-attributed evidence used to reconcile an uncertain task execution.</summary>
public sealed record TaskOutcomeReconciliationEvidence
{
    public required string ReconciliationId { get; init; }
    public required string TaskId { get; init; }
    public required string ReconcilerId { get; init; }
    public required TaskReconciliationOutcome Outcome { get; init; }
    public required string EvidenceReference { get; init; }
    public required string Reason { get; init; }
    public required DateTimeOffset ReconciledAt { get; init; }
}
