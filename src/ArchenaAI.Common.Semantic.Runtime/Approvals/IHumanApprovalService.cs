using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Identity;

namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>Coordinates human approval requests, decisions, evidence and single-use consumption.</summary>
public interface IHumanApprovalService
{
    ValueTask<ApprovalRequest> RequestForExecutionAsync(
        ActionExecutionRequest request,
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity,
        CancellationToken cancellationToken);

    ValueTask<ApprovalRequest?> GetAsync(string requestId, CancellationToken cancellationToken);

    ValueTask<ApprovalRequest> ApproveAsync(
        string requestId,
        string? reason,
        CancellationToken cancellationToken);

    ValueTask<ApprovalRequest> RejectAsync(
        string requestId,
        string? reason,
        CancellationToken cancellationToken);

    ValueTask<ApprovalRequest> CancelAsync(
        string requestId,
        CancellationToken cancellationToken);

    ValueTask<ApprovalEvidence?> GetEvidenceAsync(
        string requestId,
        CancellationToken cancellationToken);

    ValueTask<bool> TryConsumeAsync(
        ActionExecutionRequest request,
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity,
        ApprovalEvidence evidence,
        CancellationToken cancellationToken);
}
