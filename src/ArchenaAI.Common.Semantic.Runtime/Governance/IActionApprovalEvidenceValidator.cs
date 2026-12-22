using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Approvals;
using ArchenaAI.Common.Semantic.Runtime.Identity;

namespace ArchenaAI.Common.Semantic.Runtime.Governance;

/// <summary>Validates request-bound human approval and atomically consumes approved evidence.</summary>
public interface IActionApprovalEvidenceValidator
{
    ValueTask<ApprovalValidationResult> ValidateAsync(
        ActionExecutionRequest request,
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity,
        CancellationToken cancellationToken);
}
