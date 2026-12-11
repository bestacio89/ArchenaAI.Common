using ArchenaAI.Common.Semantic.Kernel.Memory;
using ArchenaAI.Common.Semantic.Kernel.Memory.Contracts;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ArchenaAI.Common.Semantic.Kernel.Extensions;

/// <summary>
/// Registers semantic and symbolic memory components.
/// </summary>
public static class MemoryExtensions
{
    /// <summary>
    /// Registers default memory providers without replacing application-supplied providers.
    /// </summary>
    public static IServiceCollection AddKernelMemory(
        this IServiceCollection services,
        IConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(configuration);

        services.AddHttpClient<VectorMemoryProvider>((provider, client) =>
        {
            var endpoint = configuration["Kernel:Memory:VectorEndpoint"] ?? "http://localhost:8000";
            client.BaseAddress = new Uri(endpoint, UriKind.Absolute);
        });

        services.TryAddScoped<IVectorMemoryProvider>(provider =>
            provider.GetRequiredService<VectorMemoryProvider>());
        services.TryAddSingleton<ISymbolicMemoryProvider, InMemorySymbolicMemoryProvider>();
        services.TryAddScoped<IMemoryManager, MemoryManager>();

        return services;
    }

    /// <summary>
    /// Registers an application-provided symbolic memory implementation if none exists.
    /// </summary>
    public static IServiceCollection AddSymbolicMemory<TProvider>(this IServiceCollection services)
        where TProvider : class, ISymbolicMemoryProvider
    {
        ArgumentNullException.ThrowIfNull(services);
        services.TryAddSingleton<ISymbolicMemoryProvider, TProvider>();
        return services;
    }

    /// <summary>
    /// Registers an application-provided vector memory implementation if none exists.
    /// </summary>
    public static IServiceCollection AddVectorMemory<TProvider>(this IServiceCollection services)
        where TProvider : class, IVectorMemoryProvider
    {
        ArgumentNullException.ThrowIfNull(services);
        services.TryAddScoped<IVectorMemoryProvider, TProvider>();
        return services;
    }
}
