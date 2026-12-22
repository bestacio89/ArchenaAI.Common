using ArchenaAI.Common.MCP.Extensions;
using ArchenaAI.Common.Semantic.Kernel;
using ArchenaAI.Common.Semantic.Kernel.Configuration;
using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Execution;
using ArchenaAI.Common.Semantic.Runtime.Extensions;
using ArchenaAI.Common.Semantic.Kernel.Extensions;
using ArchenaAI.Common.Semantic.Kernel.Memory.Contracts;
using ArchenaAI.Common.Semantic.Kernel.Pipelines;
using ArchenaAI.Common.Semantic.Kernel.Skills;
using FluentAssertions;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using Moq;

namespace ArchenaAI.Common.Semantic.Kernel.Tests.DependencyInjection;

public sealed class KernelCompositionTests
{
    [Fact]
    public void AddArchenaKernel_ShouldBuildAndResolveWithScopeValidationEnabled()
    {
        var services = new ServiceCollection();
        var configuration = new ConfigurationBuilder().Build();

        services.AddLogging();
        services.AddSingleton<IConfiguration>(configuration);
        services.AddArchenaKernel(configuration);

        using var provider = services.BuildServiceProvider(new ServiceProviderOptions
        {
            ValidateScopes = true,
            ValidateOnBuild = true
        });

        using var scope = provider.CreateScope();

        var kernel = scope.ServiceProvider.GetRequiredService<IArchenaKernel>();
        var registry = scope.ServiceProvider.GetRequiredService<ISkillRegistry>();
        var executor = scope.ServiceProvider.GetRequiredService<IPipelineExecutor>();
        var options = scope.ServiceProvider.GetRequiredService<IOptions<IKernelOptions>>();

        kernel.Should().NotBeNull();
        registry.GetAllDescriptors().Should().Contain(descriptor => descriptor.Name == "reasoning");
        executor.Should().NotBeNull();
        options.Value.Should().NotBeNull();
        services.Should().NotContain(descriptor =>
            descriptor.ServiceType == typeof(
                ArchenaAI.Common.Semantic.Kernel.Orchestration.ArchenaKernelOrchestrator));
    }

    [Fact]
    public async Task AddArchenaKernel_ShouldRegisterDenyOnlyActionGatewayUntilRuntimeIsAdded()
    {
        var services = new ServiceCollection();
        var configuration = new ConfigurationBuilder().Build();
        services.AddLogging();
        services.AddArchenaKernel(configuration);

        using var provider = services.BuildServiceProvider();
        using var scope = provider.CreateScope();
        var gateway = scope.ServiceProvider.GetRequiredService<IActionExecutionGateway>();

        var result = await gateway.ExecuteAsync(
            new ActionExecutionRequest
            {
                ActionName = "not-registered",
                Input = "proposal",
                Arguments = new Dictionary<string, object?>(),
                CorrelationId = "kernel-only-test"
            },
            CancellationToken.None);

        gateway.Should().BeOfType<DenyUnconfiguredActionExecutionGateway>();
        result.Status.Should().Be(ActionExecutionStatus.Denied);
        result.ErrorCode.Should().Be("GOVERNED_RUNTIME_NOT_CONFIGURED");
    }

    [Fact]
    public void AddArchenaSemanticRuntime_ShouldReplaceKernelFallbackGateway()
    {
        var services = new ServiceCollection();
        services.AddLogging();
        services.AddArchenaKernel(new ConfigurationBuilder().Build());

        services.AddArchenaSemanticRuntime();

        services.Count(descriptor => descriptor.ServiceType == typeof(IActionExecutionGateway))
            .Should().Be(1);
        services.Last(descriptor => descriptor.ServiceType == typeof(IActionExecutionGateway))
            .ImplementationType.Should().Be<GovernedActionExecutionGateway>();
    }

    [Fact]
    public void AddArchenaKernel_ShouldUseScopedKernelAndPipelineLifetimes()
    {
        var services = new ServiceCollection();
        services.AddLogging();
        services.AddArchenaKernel(new ConfigurationBuilder().Build());

        services.Should().Contain(descriptor =>
            descriptor.ServiceType == typeof(IArchenaKernel) &&
            descriptor.Lifetime == ServiceLifetime.Scoped);

        services.Should().Contain(descriptor =>
            descriptor.ServiceType == typeof(IPipelineExecutor) &&
            descriptor.Lifetime == ServiceLifetime.Scoped);

        services.Should().Contain(descriptor =>
            descriptor.ServiceType == typeof(ISkillRegistry) &&
            descriptor.Lifetime == ServiceLifetime.Scoped);
    }

    [Fact]
    public void AddArchenaKernel_ShouldNotRegisterTheRegistryDependentValidationBehavior()
    {
        var services = new ServiceCollection();
        services.AddLogging();
        services.AddArchenaKernel(new ConfigurationBuilder().Build());

        services.Where(descriptor => descriptor.ServiceType == typeof(IKernelPipelineBehavior))
            .Select(descriptor => descriptor.ImplementationType?.FullName)
            .Should().NotContain(
                "ArchenaAI.Common.Semantic.Kernel.Pipelines.Behaviours.ValidationBehavior");
    }

    [Fact]
    public void AddArchenaKernel_ShouldPreserveApplicationProvidedSymbolicMemory()
    {
        var services = new ServiceCollection();
        var symbolicMemory = Mock.Of<ISymbolicMemoryProvider>();
        services.AddSingleton(symbolicMemory);

        services.AddLogging();
        services.AddArchenaKernel(new ConfigurationBuilder().Build());

        services.Count(descriptor => descriptor.ServiceType == typeof(ISymbolicMemoryProvider))
            .Should().Be(1);

        services.Should().Contain(descriptor =>
            descriptor.ServiceType == typeof(ISymbolicMemoryProvider) &&
            descriptor.ImplementationInstance == symbolicMemory);
    }

    [Fact]
    public void AddArchenaMcp_ShouldBeIdempotentAndIndependent()
    {
        var services = new ServiceCollection();

        services.AddArchenaMcp();
        services.AddArchenaMcp();

        services.Count(descriptor => descriptor.ServiceType ==
            typeof(ArchenaAI.Common.MCP.Abstractions.IPolicyEvaluator)).Should().Be(2);

        services.Count(descriptor => descriptor.ServiceType ==
            typeof(ArchenaAI.Common.MCP.Tribunals.RuntimeTribunal)).Should().Be(1);
    }
}

public sealed class SkillRegistryValidationTests
{
    [Fact]
    public async Task ExecuteAsync_ShouldRejectInputThatDoesNotMatchTheSkillDescriptor()
    {
        var executor = new Mock<IPipelineExecutor>();
        executor.Setup(pipeline => pipeline.ExecuteAsync(
                It.IsAny<Func<Task<SkillResult>>>(),
                It.IsAny<CancellationToken>()))
            .Returns((Func<Task<SkillResult>> operation, CancellationToken _) => operation());

        var registry = new SkillRegistry(executor.Object, [new TypedSkill()]);

        var act = () => registry.ExecuteAsync("typed", SkillContext.From(42));

        await act.Should().ThrowAsync<InvalidCastException>();
        executor.Verify(
            pipeline => pipeline.ExecuteAsync(
                It.IsAny<Func<Task<SkillResult>>>(),
                It.IsAny<CancellationToken>()),
            Times.Never);
    }

    [Fact]
    public async Task ExecuteAsync_ShouldRejectOutputThatDoesNotMatchTheSkillDescriptor()
    {
        var executor = new Mock<IPipelineExecutor>();
        executor.Setup(pipeline => pipeline.ExecuteAsync(
                It.IsAny<Func<Task<SkillResult>>>(),
                It.IsAny<CancellationToken>()))
            .Returns((Func<Task<SkillResult>> operation, CancellationToken _) => operation());

        var registry = new SkillRegistry(executor.Object, [new TypedSkill()]);

        var act = () => registry.ExecuteAsync("typed", SkillContext.From("valid input"));

        await act.Should().ThrowAsync<InvalidCastException>()
            .WithMessage("*returned type*System.String*expected*System.Int32*");
    }

    private sealed class TypedSkill : IArchenaSkill
    {
        public string Name => "typed";

        public SkillDescriptor Descriptor { get; } = new(
            name: "typed",
            inputType: typeof(string),
            outputType: typeof(int));

        public async Task<SkillResult> ExecuteAsync(
            SkillContext context,
            CancellationToken cancellationToken = default)
        {
            await Task.CompletedTask.ConfigureAwait(false);
            return SkillResult.FromSuccess("invalid output");
        }
    }
}
