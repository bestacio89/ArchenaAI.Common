using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Identity;

namespace ArchenaAI.Common.Semantic.Runtime.Governance;

/// <summary>Validates trusted evidence for actions requiring human approval.</summary>
public interface IActionApprovalEvidenceValidator
{
    ValueTask<bool> IsValidAsync(
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity,
        string correlationId,
        CancellationToken cancellationToken);
}