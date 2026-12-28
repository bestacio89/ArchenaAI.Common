using ArchenaAI.Common.Semantic.Runtime.Agents.Definitions;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ArchenaAI.Common.Semantic.Runtime.Extensions;

/// <summary>Registers A6 definition loading; the host supplies the authenticated specification source and typed profiles.</summary>
public static class AgentDefinitionCatalogServiceCollectionExtensions
{
    public static IServiceCollection AddArchenaAgentDefinitions(
        this IServiceCollection services,
        Action<AgentDefinitionCatalogOptions>? configure = null)
    {
        ArgumentNullException.ThrowIfNull(services);

        var options = new AgentDefinitionCatalogOptions();
        configure?.Invoke(options);
        if (options.RequiredProfileIds is null ||
            options.RequiredProfileIds.Count == 0 ||
            options.RequiredProfileIds.Any(string.IsNullOrWhiteSpace) ||
            options.RequiredProfileIds.Distinct(StringComparer.OrdinalIgnoreCase).Count() != options.RequiredProfileIds.Count)
        {
            throw new ArgumentException("Required specialist profile identifiers must be non-empty and unique.", nameof(configure));
        }

        services.TryAddSingleton(options);
        services.TryAddScoped<AgentDefinitionCatalogLoader>();
        return services;
    }
}
