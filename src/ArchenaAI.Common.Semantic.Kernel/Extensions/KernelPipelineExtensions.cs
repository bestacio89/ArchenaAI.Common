using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Kernel.Pipelines;
using ArchenaAI.Common.Semantic.Kernel.Planning;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ArchenaAI.Common.Semantic.Kernel.Extensions;

/// <summary>
/// Registers action processing in the semantic-kernel pipeline.
/// </summary>
public static class KernelPipelineExtensions
{
    /// <summary>
    /// Registers the scoped action registry, planner, and action pipeline behavior.
    /// </summary>
    public static IServiceCollection AddKernelActionPipeline(this IServiceCollection services)
    {
        ArgumentNullException.ThrowIfNull(services);

        services.TryAddScoped<ActionRegistry>();
        services.TryAddScoped<IActionExecutionGateway, DenyUnconfiguredActionExecutionGateway>();
        services.TryAddScoped<LLMActionPlanner>();
        services.TryAddEnumerable(
            ServiceDescriptor.Scoped<IKernelPipelineBehavior, LLMActionPipelineBehavior>());

        return services;
    }
}
