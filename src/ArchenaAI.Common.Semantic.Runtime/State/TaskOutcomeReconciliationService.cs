namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Validates and atomically applies evidence-backed reconciliation of uncertain execution outcomes.</summary>
public sealed class TaskOutcomeReconciliationService(
    ITaskExecutionStore store,
    ITaskOutcomeReconciliationValidator validator,
    TimeProvider timeProvider)
{
    public async ValueTask<TaskExecutionSnapshot?> ReconcileAsync(
        string taskId,
        long expectedVersion,
        TaskOutcomeReconciliationEvidence evidence,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(evidence);

        var snapshot = await store.GetAsync(taskId, cancellationToken).ConfigureAwait(false);
        if (snapshot is null ||
            snapshot.Version != expectedVersion ||
            snapshot.Status != TaskExecutionStatus.ReconciliationRequired)
        {
            return null;
        }

        if (!Enum.IsDefined(evidence.Outcome) ||
            !string.Equals(evidence.TaskId, taskId, StringComparison.Ordinal) ||
            string.IsNullOrWhiteSpace(evidence.ReconciliationId) ||
            string.IsNullOrWhiteSpace(evidence.ReconcilerId) ||
            string.IsNullOrWhiteSpace(evidence.EvidenceReference) ||
            string.IsNullOrWhiteSpace(evidence.Reason))
        {
            throw new ArgumentException("Reconciliation evidence is incomplete or bound to another task.", nameof(evidence));
        }

        if (!await validator.ValidateAsync(evidence, cancellationToken).ConfigureAwait(false))
        {
            throw new UnauthorizedAccessException("The host did not validate the reconciliation evidence.");
        }

        return await store.TryReconcileOutcomeAsync(
            taskId,
            expectedVersion,
            evidence,
            timeProvider.GetUtcNow(),
            cancellationToken).ConfigureAwait(false);
    }
}
