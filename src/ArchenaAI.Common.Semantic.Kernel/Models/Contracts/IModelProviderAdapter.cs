namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>
/// Provider-specific boundary. Implementations translate native SDK semantics into Kernel contracts;
/// they never execute proposed tools or make governance decisions.
/// </summary>
public interface IModelProviderAdapter
{
    string ProviderId { get; }

    ValueTask<ModelProviderCapabilities> GetCapabilitiesAsync(
        ModelTarget target,
        CancellationToken cancellationToken);

    ValueTask<ModelResponse> GenerateAsync(
        ModelRequest request,
        CancellationToken cancellationToken);

    IAsyncEnumerable<ModelStreamUpdate> StreamAsync(
        ModelRequest request,
        CancellationToken cancellationToken);
}
