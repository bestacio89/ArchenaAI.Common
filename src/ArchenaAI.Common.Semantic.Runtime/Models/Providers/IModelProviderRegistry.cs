using ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

namespace ArchenaAI.Common.Semantic.Runtime.Models.Providers;

/// <summary>Resolves an explicitly selected provider adapter; it never chooses a fallback.</summary>
public interface IModelProviderRegistry
{
    IReadOnlyCollection<string> ProviderIds { get; }

    IModelProviderAdapter Resolve(string providerId);
}
