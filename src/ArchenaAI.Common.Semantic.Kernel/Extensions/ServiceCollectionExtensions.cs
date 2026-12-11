using ArchenaAI.Common.Semantic.Kernel.Builders;
using ArchenaAI.Common.Semantic.Kernel.Configuration;
using ArchenaAI.Common.Semantic.Kernel.Connectors.LLM;
using ArchenaAI.Common.Semantic.Kernel.Extensions;
using ArchenaAI.Common.Semantic.Kernel.Orchestration;
using ArchenaAI.Common.Semantic.Kernel.Skills;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Options;

namespace ArchenaAI.Common.Semantic.Kernel.Extensions;

/// <summary>
/// Registers the ArchenaAI semantic-kernel composition.
/// </summary>
public static class ServiceCollectionExtensions
{
    /// <summary>
    /// Registers the semantic kernel, its scoped execution pipeline, memory services,
    /// default skills, and the supporting LLM connector.
    /// </summary>
    public static IServiceCollection AddArchenaKernel(
        this IServiceCollection services,
        IConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(configuration);

        services.Configure<LoopOptions>(configuration.GetSection("Kernel:LoopOptions"));
        services.Configure<KernelOptions>(configuration.GetSection("Kernel"));

        services.TryAddSingleton<IOptions<IKernelOptions>>(provider =>
            Options.Create<IKernelOptions>(
                provider.GetRequiredService<IOptions<KernelOptions>>().Value));

        services.AddHttpClient<LLMConnector>();
        services.TryAddScoped<ILLMConnector>(provider =>
            provider.GetRequiredService<LLMConnector>());

        services.AddSemanticKernelPipeline();
        services.AddKernelActionPipeline();
        services.AddKernelMemory(configuration);
        services.AddDefaultSkills();

        services.TryAddScoped<ISkillRegistry, SkillRegistry>();
        services.TryAddScoped<IArchenaKernel, ArchenaKernel>();
        services.TryAddScoped<ArchenaKernelOrchestrator>();

        services.TryAddScoped<ArchenaKernelBuilder>();
        services.TryAddScoped<IArchenaKernelBuilder>(provider =>
            provider.GetRequiredService<ArchenaKernelBuilder>());

        return services;
    }
}
