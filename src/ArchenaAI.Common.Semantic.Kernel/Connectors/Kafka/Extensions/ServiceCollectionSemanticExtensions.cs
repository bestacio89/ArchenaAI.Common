using ArchenaAI.Common.Semantic.Kernel;
using ArchenaAI.Common.Semantic.Kernel.Connectors.Kafka;
using ArchenaAI.Common.Semantic.Kernel.Messaging;
using ArchenaAI.Common.Semantic.Kernel.Orchestration;
using Franz.Common.DependencyInjection.Extensions;
using Franz.Common.Messaging.Kafka.Extensions;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Logging;

namespace ArchenaAI.Common.Semantic.Kernel.Connectors.Kafka.Extensions;

/// <summary>
/// Provides extension methods for integrating Franz messaging with the ArchenaAI Semantic Kernel.
/// </summary>
public static class ServiceCollectionSemanticExtensions
{
    /// <summary>
    /// Adds Franz Kafka messaging infrastructure, its semantic adapter, and
    /// the Kafka-backed semantic orchestration services.
    /// </summary>
    public static IServiceCollection AddSemanticMessaging(
        this IServiceCollection services,
        IConfiguration configuration)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(configuration);

        services.AddKafkaMessaging(configuration);
        services.AddNoDuplicateScoped<IKafkaConnector, KafkaConnector>();
        services.AddNoDuplicateSingleton<ISemanticMessageSerializer, SemanticMessageSerializer>();

        services.TryAddScoped<SemanticOrchestrator>();
        services.TryAddScoped<ArchenaKernelOrchestrator>();

        services.AddLogging(builder =>
        {
            builder.AddFilter(
                "ArchenaAI.Common.Semantic.Kernel.Connectors.Kafka",
                LogLevel.Information);
        });

        return services;
    }
}
