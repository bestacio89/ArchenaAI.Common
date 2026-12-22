using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Identity;

namespace ArchenaAI.Common.Semantic.Runtime.Governance;

/// <summary>Rejects approval-required actions until a trusted approval validator is configured.</summary>
public sealed class DenyUnconfiguredActionApprovalEvidenceValidator : IActionApprovalEvidenceValidator
{
    public ValueTask<bool> IsValidAsync(
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity,
        string correlationId,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(action);
        ArgumentNullException.ThrowIfNull(identity);
        ArgumentException.ThrowIfNullOrWhiteSpace(correlationId);
        cancellationToken.ThrowIfCancellationRequested();
        return ValueTask.FromResult(false);
    }
}