using ArchenaAI.Common.Semantic.Kernel.Pipelines;
using ArchenaAI.Common.Semantic.Kernel.Pipelines.Behaviours;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace ArchenaAI.Common.Semantic.Kernel.Extensions;

/// <summary>
/// Registers the default semantic-kernel pipeline.
/// </summary>
public static class PipelineExtensions
{
    /// <summary>
    /// Registers the semantic-kernel behaviors and scoped pipeline executor.
    /// Behavior registration order defines the outer-to-inner execution order.
    /// </summary>
    public static IServiceCollection AddSemanticKernelPipeline(this IServiceCollection services)
    {
        ArgumentNullException.ThrowIfNull(services);

        services.TryAddEnumerable(
            ServiceDescriptor.Scoped<IKernelPipelineBehavior, LoggingBehavior>());
        services.TryAddEnumerable(
            ServiceDescriptor.Scoped<IKernelPipelineBehavior, ResilienceBehavior>());
        services.TryAddEnumerable(
            ServiceDescriptor.Scoped<IKernelPipelineBehavior, SymbolicMemoryKernelBehavior>());
        services.TryAddEnumerable(
            ServiceDescriptor.Scoped<IKernelPipelineBehavior, VectorMemoryKernelBehavior>());
        services.TryAddEnumerable(
            ServiceDescriptor.Scoped<IKernelPipelineBehavior, RetryBehavior>());
        services.TryAddEnumerable(
            ServiceDescriptor.Scoped<IKernelPipelineBehavior, TimeoutBehavior>());

        services.TryAddScoped<IPipelineExecutor, PipelineExecutor>();

        return services;
    }
}
