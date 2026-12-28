using ArchenaAI.Common.Semantic.Kernel.Models.Contracts;
using ArchenaAI.Common.Semantic.Runtime.Extensions;
using ArchenaAI.Common.Semantic.Runtime.Models.Providers;
using FluentAssertions;
using Microsoft.Extensions.DependencyInjection;

namespace ArchenaAI.Common.Kernel.Tests.Runtime.Models;

public sealed class ModelProviderRegistryTests
{
    [Fact]
    public void Constructor_RejectsDuplicateProviderIdentifiers()
    {
        var act = () => new ModelProviderRegistry(
        [
            new StubModelProviderAdapter("openai"),
            new StubModelProviderAdapter(" OpenAI ")
        ]);

        act.Should().Throw<InvalidOperationException>()
            .WithMessage("*already registered*");
    }

    [Fact]
    public void Resolve_UsesCanonicalProviderIdentifier()
    {
        var adapter = new StubModelProviderAdapter("openai");
        var registry = new ModelProviderRegistry([adapter]);

        registry.Resolve(" OpenAI ").Should().BeSameAs(adapter);
    }

    [Fact]
    public void Resolve_DoesNotFallbackForUnknownProvider()
    {
        var registry = new ModelProviderRegistry([new StubModelProviderAdapter("openai")]);

        var act = () => registry.Resolve("anthropic");

        act.Should().Throw<KeyNotFoundException>()
            .WithMessage("*anthropic*");
    }

    [Fact]
    public void ProviderIds_AreStableAndReadOnly()
    {
        var registry = new ModelProviderRegistry(
        [
            new StubModelProviderAdapter("google"),
            new StubModelProviderAdapter("openai")
        ]);

        registry.ProviderIds.Should().Equal("google", "openai");
        registry.ProviderIds.Should().BeAssignableTo<IReadOnlyCollection<string>>();
    }

    [Fact]
    public void AddArchenaModelProvider_RegistersScopedAdapterAndRegistry()
    {
        var services = new ServiceCollection();
        services.AddArchenaModelProvider<RegisteredModelProviderAdapter>();

        using var provider = services.BuildServiceProvider();
        using var scope = provider.CreateScope();

        var registry = scope.ServiceProvider.GetRequiredService<IModelProviderRegistry>();

        registry.Resolve("test-provider").Should().BeOfType<RegisteredModelProviderAdapter>();
    }

    private sealed class StubModelProviderAdapter(string providerId) : IModelProviderAdapter
    {
        public string ProviderId { get; } = providerId;

        public ValueTask<ModelProviderCapabilities> GetCapabilitiesAsync(
            ModelTarget target,
            CancellationToken cancellationToken) =>
            ValueTask.FromResult(new ModelProviderCapabilities(ModelProviderCapability.None));

        public ValueTask<ModelResponse> GenerateAsync(
            ModelRequest request,
            CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public async IAsyncEnumerable<ModelStreamUpdate> StreamAsync(
            ModelRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken)
        {
            await Task.CompletedTask;
            yield break;
        }
    }

    private sealed class RegisteredModelProviderAdapter : IModelProviderAdapter
    {
        public RegisteredModelProviderAdapter()
        {
        }

        public string ProviderId => "test-provider";

        public ValueTask<ModelProviderCapabilities> GetCapabilitiesAsync(
            ModelTarget target,
            CancellationToken cancellationToken) =>
            ValueTask.FromResult(new ModelProviderCapabilities(ModelProviderCapability.None));

        public ValueTask<ModelResponse> GenerateAsync(
            ModelRequest request,
            CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public async IAsyncEnumerable<ModelStreamUpdate> StreamAsync(
            ModelRequest request,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken)
        {
            await Task.CompletedTask;
            yield break;
        }
    }
}
