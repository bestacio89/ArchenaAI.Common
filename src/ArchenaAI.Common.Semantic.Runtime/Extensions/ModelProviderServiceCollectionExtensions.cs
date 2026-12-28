using ArchenaAI.Common.Semantic.Kernel.Models.Contracts;
using ArchenaAI.Common.Semantic.Runtime.Models.Providers;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ArchenaAI.Common.Semantic.Runtime.Extensions;

/// <summary>Registers the provider-neutral model adapter registry and host-selected provider adapters.</summary>
public static class ModelProviderServiceCollectionExtensions
{
    public static IServiceCollection AddArchenaModelProviders(this IServiceCollection services)
    {
        ArgumentNullException.ThrowIfNull(services);
        services.TryAddScoped<IModelProviderRegistry, ModelProviderRegistry>();
        return services;
    }

    public static IServiceCollection AddArchenaModelProvider<TAdapter>(this IServiceCollection services)
        where TAdapter : class, IModelProviderAdapter
    {
        ArgumentNullException.ThrowIfNull(services);
        services.AddArchenaModelProviders();
        services.AddScoped<IModelProviderAdapter, TAdapter>();
        return services;
    }
}
