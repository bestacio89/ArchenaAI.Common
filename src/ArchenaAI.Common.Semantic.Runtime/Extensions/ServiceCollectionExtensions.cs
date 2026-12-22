using ArchenaAI.Common.MCP.Extensions;
using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Auditing;
using ArchenaAI.Common.Semantic.Runtime.Execution;
using ArchenaAI.Common.Semantic.Runtime.Governance;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ArchenaAI.Common.Semantic.Runtime.Extensions;

/// <summary>Registers the governed Semantic Runtime integration.</summary>
public static class ServiceCollectionExtensions
{
    /// <summary>
    /// Registers MCP policies and the mandatory governed action gateway.
    /// The host must register IActionExecutionIdentityResolver before resolving
    /// the gateway. No default identity resolver is provided.
    /// </summary>
    public static IServiceCollection AddArchenaSemanticRuntime(this IServiceCollection services)
    {
        ArgumentNullException.ThrowIfNull(services);
        services.AddLogging();
        services.AddArchenaMcp();
        services.TryAddSingleton<TimeProvider>(TimeProvider.System);
        services.TryAddSingleton<IAuthorityRevocationValidator, FailClosedAuthorityRevocationValidator>();
        services.TryAddSingleton<IActionApprovalEvidenceValidator, DenyUnconfiguredActionApprovalEvidenceValidator>();
        services.TryAddSingleton<IActionExecutionAuditSink, LoggingActionExecutionAuditSink>();
        services.RemoveAll<IActionExecutionGateway>();
        services.AddScoped<IActionExecutionGateway, GovernedActionExecutionGateway>();
        return services;
    }
}