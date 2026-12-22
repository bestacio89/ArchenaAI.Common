namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>
/// Durable approval ledger contract. Implementations must make create-or-get and every
/// version-checked transition atomic, preserve decision records, and survive process restart.
/// </summary>
public interface IApprovalRequestStore
{
    ValueTask<ApprovalRequest> CreateOrGetPendingAsync(
        ApprovalRequest request,
        CancellationToken cancellationToken);

    ValueTask<ApprovalRequest?> GetAsync(
        string requestId,
        CancellationToken cancellationToken);

    ValueTask<bool> TryTransitionAsync(
        string requestId,
        long expectedVersion,
        ApprovalRequestStatus targetStatus,
        ApprovalDecision? decision,
        CancellationToken cancellationToken);
}
