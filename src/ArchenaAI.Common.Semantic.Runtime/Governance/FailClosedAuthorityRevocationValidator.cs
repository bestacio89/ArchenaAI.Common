using ArchenaAI.Common.MCP.Abstractions;

namespace ArchenaAI.Common.Semantic.Runtime.Governance;

/// <summary>
/// Safe default until a host supplies a revocation store. Revocable authorities
/// are rejected because their current status cannot otherwise be established.
/// </summary>
public sealed class FailClosedAuthorityRevocationValidator : IAuthorityRevocationValidator
{
    public ValueTask<bool> IsRevokedAsync(IAuthorityToken authority, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(authority);
        cancellationToken.ThrowIfCancellationRequested();
        return ValueTask.FromResult(authority.Revocable);
    }
}