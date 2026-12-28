using System.Text.Json;
using ArchenaAI.Common.Semantic.Kernel.Models.Contracts;
using FluentAssertions;

namespace ArchenaAI.Common.Kernel.Tests.Tests.Models;

public sealed class ModelContractTests
{
    [Fact]
    public void ModelTarget_NormalizesProviderIdentifier()
    {
        var target = new ModelTarget(" OpenAI ", "gpt-model");

        target.ProviderId.Should().Be("openai");
        target.ModelId.Should().Be("gpt-model");
    }

    [Theory]
    [InlineData("")]
    [InlineData("  ")]
    [InlineData("../provider")]
    [InlineData("-provider")]
    [InlineData("provider/name")]
    public void ModelProviderIdentifier_RejectsInvalidIdentifiers(string providerId)
    {
        var act = () => ModelProviderIdentifier.Normalize(providerId);

        act.Should().Throw<ArgumentException>();
    }

    [Fact]
    public void ModelRequest_SnapshotsMessagesAndTools_AndRequiresToolCalling()
    {
        using var schema = JsonDocument.Parse("""{"type":"object"}""");
        var messages = new List<ModelMessage>
        {
            new(ModelMessageRole.User, "Inspect this task.")
        };
        var tools = new List<ModelToolDefinition>
        {
            new("read_file", "Read a file.", schema.RootElement)
        };

        var request = new ModelRequest(
            new ModelTarget("openai", "model-x"),
            "correlation-1",
            messages,
            new ModelGenerationOptions(512),
            tools);

        messages.Clear();
        tools.Clear();

        request.Messages.Should().ContainSingle();
        request.Tools.Should().ContainSingle();
        request.RequiredCapabilities.Should().HaveFlag(ModelProviderCapability.ToolCalling);
    }

    [Fact]
    public void ModelRequest_InfersDeveloperAndStructuredOutputRequirements()
    {
        using var schema = JsonDocument.Parse("""{"type":"object"}""");

        var request = new ModelRequest(
            new ModelTarget("openai", "model-x"),
            "correlation-1",
            [new ModelMessage(ModelMessageRole.Developer, "Use a concise style.")],
            new ModelGenerationOptions(512, jsonSchema: schema.RootElement));

        request.RequiredCapabilities.Should().HaveFlag(ModelProviderCapability.DeveloperMessages);
        request.RequiredCapabilities.Should().HaveFlag(ModelProviderCapability.StructuredOutput);
        request.RequiredCapabilities.Should().HaveFlag(ModelProviderCapability.JsonSchemaOutput);
    }

    [Fact]
    public void ModelRequest_RequiresParallelCapabilityWhenRequested()
    {
        using var schema = JsonDocument.Parse("""{"type":"object"}""");
        var tools = new[]
        {
            new ModelToolDefinition("read_file", "Read a file.", schema.RootElement),
            new ModelToolDefinition("search", "Search files.", schema.RootElement)
        };

        var request = new ModelRequest(
            new ModelTarget("openai", "model-x"),
            "correlation-1",
            [new ModelMessage(ModelMessageRole.User, "Inspect.")],
            new ModelGenerationOptions(512),
            tools,
            allowParallelToolCalls: true);

        request.RequiredCapabilities.Should().HaveFlag(ModelProviderCapability.ParallelToolCalling);
    }

    [Fact]
    public void ModelRequest_RejectsParallelCallsWithoutMultipleTools()
    {
        using var schema = JsonDocument.Parse("""{"type":"object"}""");
        var tools = new[]
        {
            new ModelToolDefinition("read_file", "Read a file.", schema.RootElement)
        };

        var act = () => new ModelRequest(
            new ModelTarget("openai", "model-x"),
            "correlation-1",
            [new ModelMessage(ModelMessageRole.User, "Inspect.")],
            new ModelGenerationOptions(512),
            tools,
            allowParallelToolCalls: true);

        act.Should().Throw<ArgumentException>();
    }

    [Fact]
    public void ModelRequest_RejectsDuplicateToolNames()
    {
        using var schema = JsonDocument.Parse("""{"type":"object"}""");
        var tools = new[]
        {
            new ModelToolDefinition("lookup", "First.", schema.RootElement),
            new ModelToolDefinition("lookup", "Second.", schema.RootElement)
        };

        var act = () => new ModelRequest(
            new ModelTarget("openai", "model-x"),
            "correlation-1",
            [new ModelMessage(ModelMessageRole.User, "Run.")],
            new ModelGenerationOptions(128),
            tools);

        act.Should().Throw<ArgumentException>();
    }

    [Fact]
    public void ModelToolDefinition_RejectsNonObjectSchema()
    {
        using var schema = JsonDocument.Parse("""["not","an","object"]""");

        var act = () => new ModelToolDefinition("lookup", "Lookup.", schema.RootElement);

        act.Should().Throw<ArgumentException>();
    }

    [Fact]
    public void ModelMessage_RequiresCallIdentifierForToolResult()
    {
        var act = () => new ModelMessage(ModelMessageRole.Tool, "Result.");

        act.Should().Throw<ArgumentException>();
    }

    [Fact]
    public void ModelResponse_RequiresProposalWhenFinishReasonIsToolCalls()
    {
        var act = () => new ModelResponse(
            new ModelTarget("openai", "model-x"),
            "response-1",
            string.Empty,
            ModelFinishReason.ToolCalls);

        act.Should().Throw<ArgumentException>();
    }

    [Fact]
    public void ModelResponse_SnapshotsToolCallProposals()
    {
        using var arguments = JsonDocument.Parse("""{"path":"README.md"}""");
        var calls = new List<ModelToolCallProposal>
        {
            new("call-1", "read_file", arguments.RootElement)
        };

        var response = new ModelResponse(
            new ModelTarget("openai", "model-x"),
            "response-1",
            string.Empty,
            ModelFinishReason.ToolCalls,
            toolCalls: calls);

        calls.Clear();

        response.ToolCalls.Should().ContainSingle();
        response.ToolCalls[0].Arguments.GetProperty("path").GetString().Should().Be("README.md");
    }

    [Fact]
    public void ModelGenerationOptions_RejectsNonObjectJsonSchema()
    {
        using var schema = JsonDocument.Parse("""["invalid"]""");

        var act = () => new ModelGenerationOptions(128, jsonSchema: schema.RootElement);

        act.Should().Throw<ArgumentException>();
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void ModelGenerationOptions_RejectsNonPositiveOutputBudget(int maximumOutputTokens)
    {
        var act = () => new ModelGenerationOptions(maximumOutputTokens);

        act.Should().Throw<ArgumentOutOfRangeException>();
    }

    [Fact]
    public void ModelGenerationOptions_RejectsInvalidTopP()
    {
        var act = () => new ModelGenerationOptions(128, topP: 1.1);

        act.Should().Throw<ArgumentOutOfRangeException>();
    }

    [Fact]
    public void ModelUsage_RejectsNegativeTokenCounts()
    {
        var act = () => new ModelUsage(inputTokens: -1);

        act.Should().Throw<ArgumentOutOfRangeException>();
    }

    [Fact]
    public void ModelStreamUpdate_RequiresValidTypedPayload()
    {
        var update = ModelStreamUpdate.CreateTextDelta("delta");

        update.Kind.Should().Be(ModelStreamUpdateKind.TextDelta);
        update.TextDelta.Should().Be("delta");
        update.ToolCall.Should().BeNull();
    }
}
