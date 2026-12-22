using ArchenaAI.Common.MCP.Abstractions;

namespace ArchenaAI.Common.Semantic.Runtime.Governance;

/// <summary>Checks whether an authority token has been revoked.</summary>
public interface IAuthorityRevocationValidator
{
    ValueTask<bool> IsRevokedAsync(IAuthorityToken authority, CancellationToken cancellationToken);
}