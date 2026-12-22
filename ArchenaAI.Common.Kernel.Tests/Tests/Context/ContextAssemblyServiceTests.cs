using ArchenaAI.Common.Semantic.Kernel.Context;
using ArchenaAI.Common.Semantic.Runtime.Context;
using FluentAssertions;

namespace ArchenaAI.Common.Kernel.Tests.Tests.Context;

public sealed class ContextAssemblyServiceTests
{
    private static ContextRequest Request(ContextBudget? budget = null) =>
        new("project-1", "repo-1", "task-1", "backend-agent", "correlation-1", "revision-1",
            "Implement bounded context assembly", budget ?? new ContextBudget(100, 10, 10, 5));

    private static ContextItem Item(string id, string content, int priority = 1, bool mandatory = false,
        string? projectId = null, string sourceId = "source-a") =>
        new(id, sourceId, projectId ?? "project-1", "repo-1", "task-1", "backend-agent",
            "revision-1", content, priority, mandatory);

    private sealed class Source(string sourceId, params ContextItem[] items) : IContextSource
    {
        public string SourceId { get; } = sourceId;
        public ValueTask<IReadOnlyList<ContextItem>> RetrieveAsync(ContextRequest request, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            return ValueTask.FromResult<IReadOnlyList<ContextItem>>(items);
        }
    }

    [Fact]
    public async Task AssembleAsync_ShouldSelectMandatoryThenHighestPriorityInStableOrder()
    {
        var service = new ContextAssemblyService(
            [new Source("source-a", Item("low", "low", 1), Item("mandatory", "must", 0, true)),
             new Source("source-b", Item("high", "high", 9, sourceId: "source-b"))],
            new ConservativeContextTokenEstimator());

        var package = await service.AssembleAsync(Request(), CancellationToken.None);

        package.Items.Select(item => item.Id).Should().Equal("mandatory", "high", "low");
        package.EstimatedTokens.Should().Be(5);
        package.Selections.Should().OnlyContain(selection => selection.Included);
    }

    [Fact]
    public async Task AssembleAsync_ShouldRejectCrossProjectContext()
    {
        var service = new ContextAssemblyService([new Source("source-a", Item("foreign", "secret", projectId: "project-2"))],
            new ConservativeContextTokenEstimator());

        var act = () => service.AssembleAsync(Request(), CancellationToken.None).AsTask();

        await act.Should().ThrowAsync<InvalidOperationException>().WithMessage("*violates the requested*scope*");
    }

    [Fact]
    public async Task AssembleAsync_ShouldExcludeOptionalItemsWhenBudgetIsExhausted()
    {
        var budget = new ContextBudget(20, 7, 8, 5);
        var service = new ContextAssemblyService([new Source("source-a",
            Item("mandatory", "123456789012345", mandatory: true),
            Item("optional", "123456789012345"))], new ConservativeContextTokenEstimator());

        var package = await service.AssembleAsync(Request(budget), CancellationToken.None);

        package.Items.Should().ContainSingle(item => item.Id == "mandatory");
        package.Selections.Should().Contain(selection => selection.ItemId == "optional" && !selection.Included && selection.Reason == "TokenBudgetExceeded");
    }

    [Fact]
    public async Task AssembleAsync_ShouldFailWhenMandatoryContextCannotFit()
    {
        var budget = new ContextBudget(20, 5, 5, 5);
        var service = new ContextAssemblyService([new Source("source-a", Item("mandatory", new string('x', 60), mandatory: true))],
            new ConservativeContextTokenEstimator());

        var act = () => service.AssembleAsync(Request(budget), CancellationToken.None).AsTask();

        await act.Should().ThrowAsync<InvalidOperationException>().WithMessage("*Mandatory context item*");
    }

    [Fact]
    public async Task AssembleAsync_ShouldDeduplicateNormalizedContentDeterministically()
    {
        var service = new ContextAssemblyService(
            [new Source("source-a", Item("first", "same   content", 5)),
             new Source("source-b", Item("second", "same content", 5, sourceId: "source-b"))],
            new ConservativeContextTokenEstimator());

        var package = await service.AssembleAsync(Request(), CancellationToken.None);

        package.Items.Should().ContainSingle(item => item.Id == "first");
        package.Selections.Should().Contain(selection => selection.ItemId == "second" && selection.Reason == "DuplicateContent");
    }

    [Fact]
    public async Task AssembleAsync_ShouldHonorCancellationBeforeRetrieval()
    {
        var service = new ContextAssemblyService([new Source("source-a", Item("one", "one"))],
            new ConservativeContextTokenEstimator());
        using var cancellation = new CancellationTokenSource();
        await cancellation.CancelAsync();

        var act = () => service.AssembleAsync(Request(), cancellation.Token).AsTask();

        await act.Should().ThrowAsync<OperationCanceledException>();
    }

    [Fact]
    public void Constructor_ShouldRejectDuplicateSourceIdentifiers()
    {
        var act = () => new ContextAssemblyService([new Source("duplicate"), new Source("duplicate")],
            new ConservativeContextTokenEstimator());

        act.Should().Throw<ArgumentException>().WithMessage("*identifiers must be unique*");
    }
}
