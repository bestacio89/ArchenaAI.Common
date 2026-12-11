using ArchenaAI.Common.MCP.Abstractions;
using ArchenaAI.Common.MCP.Policies;
using ArchenaAI.Common.MCP.Tribunals;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ArchenaAI.Common.MCP.Extensions;

/// <summary>
/// Registers the MCP governance services.
/// </summary>
public static class ServiceCollectionExtensions
{
    /// <summary>
    /// Registers policy evaluators and the runtime tribunal.
    /// This registration is independent of semantic-kernel composition.
    /// </summary>
    public static IServiceCollection AddArchenaMcp(this IServiceCollection services)
    {
        ArgumentNullException.ThrowIfNull(services);

        services.TryAddEnumerable(
            ServiceDescriptor.Singleton<IPolicyEvaluator, CapabilityAuthorizationEvaluator>());
        services.TryAddEnumerable(
            ServiceDescriptor.Singleton<IPolicyEvaluator, BoundaryComplianceEvaluator>());
        services.TryAddSingleton<RuntimeTribunal>();

        return services;
    }
}
