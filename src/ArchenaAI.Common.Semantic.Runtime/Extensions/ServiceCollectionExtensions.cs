using ArchenaAI.Common.MCP.Extensions;
using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Approvals;
using ArchenaAI.Common.Semantic.Runtime.Auditing;
using ArchenaAI.Common.Semantic.Runtime.Execution;
using ArchenaAI.Common.Semantic.Runtime.Governance;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ArchenaAI.Common.Semantic.Runtime.Extensions;

/// <summary>Registers the governed Semantic Runtime integration.</summary>
public static class ServiceCollectionExtensions
{
    /// <summary>Registers MCP policies and the mandatory governed action gateway.</summary>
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

    /// <summary>
    /// Enables the human approval lifecycle. The host must register a durable IApprovalRequestStore
    /// and a trusted IApprovalAuthorityResolver before resolving approval services.
    /// </summary>
    public static IServiceCollection AddArchenaHumanApproval(this IServiceCollection services)
    {
        ArgumentNullException.ThrowIfNull(services);
        services.TryAddSingleton<IApprovalRequestFingerprintProvider, ApprovalRequestFingerprintProvider>();
        services.TryAddScoped<IHumanApprovalService, HumanApprovalService>();
        services.RemoveAll<IActionApprovalEvidenceValidator>();
        services.AddScoped<IActionApprovalEvidenceValidator, HumanApprovalEvidenceValidator>();
        return services;
    }
}
