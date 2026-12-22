using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using ArchenaAI.Common.Semantic.Runtime.Execution;
using ArchenaAI.Common.Semantic.Runtime.Orchestration;
using ArchenaAI.Common.Semantic.Runtime.Scheduling;
using ArchenaAI.Common.Semantic.Runtime.State;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ArchenaAI.Common.Semantic.Runtime.Extensions;

/// <summary>Registers deterministic task orchestration; durable store, executor and authority validator remain host-owned.</summary>
public static class TaskOrchestrationServiceCollectionExtensions
{
    public static IServiceCollection AddArchenaTaskOrchestration(
        this IServiceCollection services,
        Action<TaskExecutionOptions>? configure = null)
    {
        ArgumentNullException.ThrowIfNull(services);
        var options = new TaskExecutionOptions();
        configure?.Invoke(options);
        options.Validate();
        services.TryAddSingleton(options);
        services.TryAddSingleton<TimeProvider>(TimeProvider.System);
        services.TryAddSingleton<AgentProfileRegistry>();
        services.TryAddScoped<RuntimeOrchestrator>();
        services.TryAddScoped<RuntimeScheduler>();
        services.TryAddScoped<ExecutionEngine>();
        services.TryAddScoped<TaskQualityGateService>();
        services.TryAddScoped<TaskOutcomeReconciliationService>();
        return services;
    }
}
