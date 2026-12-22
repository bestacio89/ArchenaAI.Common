using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Identity;

namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>Creates a deterministic fingerprint for the exact proposed operation and trusted context.</summary>
public interface IApprovalRequestFingerprintProvider
{
    ApprovalRequestFingerprint Create(
        ActionExecutionRequest request,
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity);
}
