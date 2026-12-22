namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>Resolves the authenticated human principal and its approval authority from host state.</summary>
public interface IApprovalAuthorityResolver
{
    ValueTask<ApprovalPrincipal?> ResolveAsync(CancellationToken cancellationToken);
}
