using System.Collections.ObjectModel;
using ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

namespace ArchenaAI.Common.Semantic.Runtime.Models.Providers;

/// <summary>Immutable provider adapter registry built from the host's explicit DI registrations.</summary>
public sealed class ModelProviderRegistry : IModelProviderRegistry
{
    private readonly IReadOnlyDictionary<string, IModelProviderAdapter> _adapters;
    private readonly IReadOnlyCollection<string> _providerIds;

    public ModelProviderRegistry(IEnumerable<IModelProviderAdapter> adapters)
    {
        ArgumentNullException.ThrowIfNull(adapters);

        var adapterMap = new Dictionary<string, IModelProviderAdapter>(StringComparer.Ordinal);
        foreach (var adapter in adapters)
        {
            ArgumentNullException.ThrowIfNull(adapter);

            var providerId = ModelProviderIdentifier.Normalize(adapter.ProviderId);
            if (!adapterMap.TryAdd(providerId, adapter))
            {
                throw new InvalidOperationException($"A model provider adapter is already registered for '{providerId}'.");
            }
        }

        _adapters = new ReadOnlyDictionary<string, IModelProviderAdapter>(adapterMap);
        _providerIds = Array.AsReadOnly(adapterMap.Keys.Order(StringComparer.Ordinal).ToArray());
    }

    public IReadOnlyCollection<string> ProviderIds => _providerIds;

    public IModelProviderAdapter Resolve(string providerId)
    {
        var normalizedProviderId = ModelProviderIdentifier.Normalize(providerId);
        return _adapters.TryGetValue(normalizedProviderId, out var adapter)
            ? adapter
            : throw new KeyNotFoundException($"No model provider adapter is registered for '{normalizedProviderId}'.");
    }
}
