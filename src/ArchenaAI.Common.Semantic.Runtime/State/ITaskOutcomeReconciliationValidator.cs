namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Validates reconciliation evidence against trusted host identity and operational policy.</summary>
public interface ITaskOutcomeReconciliationValidator
{
    ValueTask<bool> ValidateAsync(
        TaskOutcomeReconciliationEvidence evidence,
        CancellationToken cancellationToken);
}
