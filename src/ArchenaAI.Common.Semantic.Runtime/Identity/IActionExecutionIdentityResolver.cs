using ArchenaAI.Common.Semantic.Kernel.Actions;

namespace ArchenaAI.Common.Semantic.Runtime.Identity;

/// <summary>Resolves trusted identity, authority and runtime profile for an action request.</summary>
public interface IActionExecutionIdentityResolver
{
    ValueTask<ActionExecutionIdentity?> ResolveAsync(
        ActionExecutionRequest request,
        CancellationToken cancellationToken);
}