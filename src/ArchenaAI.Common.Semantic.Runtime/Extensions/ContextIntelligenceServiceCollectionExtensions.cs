using ArchenaAI.Common.Semantic.Runtime.Context;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ArchenaAI.Common.Semantic.Runtime.Extensions;

/// <summary>Registers context assembly; concrete context sources remain host-owned and scoped to authenticated project access.</summary>
public static class ContextIntelligenceServiceCollectionExtensions
{
    public static IServiceCollection AddArchenaContextIntelligence(this IServiceCollection services)
    {
        ArgumentNullException.ThrowIfNull(services);
        services.TryAddSingleton<IContextTokenEstimator, ConservativeContextTokenEstimator>();
        services.TryAddScoped<ContextAssemblyService>();
        return services;
    }
}
