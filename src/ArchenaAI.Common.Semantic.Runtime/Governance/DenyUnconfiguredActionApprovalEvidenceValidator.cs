using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Approvals;
using ArchenaAI.Common.Semantic.Runtime.Identity;

namespace ArchenaAI.Common.Semantic.Runtime.Governance;

/// <summary>Rejects approval-required actions until a durable approval lifecycle is configured.</summary>
public sealed class DenyUnconfiguredActionApprovalEvidenceValidator : IActionApprovalEvidenceValidator
{
    public ValueTask<ApprovalValidationResult> ValidateAsync(
        ActionExecutionRequest request,
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(action);
        ArgumentNullException.ThrowIfNull(identity);
        cancellationToken.ThrowIfCancellationRequested();
        return ValueTask.FromResult(new ApprovalValidationResult
        {
            IsApprovedAndConsumed = false,
            ErrorCode = "HUMAN_APPROVAL_REQUIRED",
            ErrorMessage = "A durable human approval lifecycle is not configured."
        });
    }
}
