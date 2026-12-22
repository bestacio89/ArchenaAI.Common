using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Governance;
using ArchenaAI.Common.Semantic.Runtime.Identity;

namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>Creates pending approval requests and atomically consumes approved evidence.</summary>
public sealed class HumanApprovalEvidenceValidator(IHumanApprovalService approvalService)
    : IActionApprovalEvidenceValidator
{
    private readonly IHumanApprovalService _approvalService =
        approvalService ?? throw new ArgumentNullException(nameof(approvalService));

    public async ValueTask<ApprovalValidationResult> ValidateAsync(
        ActionExecutionRequest request,
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity,
        CancellationToken cancellationToken)
    {
        if (identity.ApprovalEvidence is null)
        {
            var pending = await _approvalService.RequestForExecutionAsync(
                request, action, identity, cancellationToken).ConfigureAwait(false);
            return new ApprovalValidationResult
            {
                IsApprovedAndConsumed = false,
                ApprovalRequestId = pending.RequestId,
                ErrorCode = pending.Status == ApprovalRequestStatus.Pending
                    ? "HUMAN_APPROVAL_REQUIRED"
                    : "APPROVAL_REQUEST_NOT_PENDING",
                ErrorMessage = $"Approval request is {pending.Status}."
            };
        }

        var consumed = await _approvalService.TryConsumeAsync(
            request, action, identity, identity.ApprovalEvidence, cancellationToken).ConfigureAwait(false);
        return new ApprovalValidationResult
        {
            IsApprovedAndConsumed = consumed,
            ApprovalRequestId = identity.ApprovalEvidence.RequestId,
            ErrorCode = consumed ? null : "APPROVAL_EVIDENCE_INVALID_OR_CONSUMED",
            ErrorMessage = consumed ? null : "Approval evidence is invalid, expired, mismatched or already consumed."
        };
    }
}
