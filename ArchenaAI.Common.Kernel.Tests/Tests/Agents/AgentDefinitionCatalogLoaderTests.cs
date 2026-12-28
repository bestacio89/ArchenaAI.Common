using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using ArchenaAI.Common.Semantic.Runtime.Agents.Definitions;
using FluentAssertions;

namespace ArchenaAI.Common.Kernel.Tests.Tests.Agents;

public sealed class AgentDefinitionCatalogLoaderTests
{
    [Fact]
    public async Task LoadAsync_BindsValidatedMarkdownToTypedProfilesAndReturnsStableCatalog()
    {
        var profiles = new[]
        {
            CreateProfile("qa-lead", AgentRole.QaLead),
            CreateProfile("business-analyst", AgentRole.BusinessAnalyst)
        };
        var source = new TestSource(
        [
            new("qa.md", Specification("qa-lead", "QaLead")),
            new("ba.md", Specification("business-analyst", "BusinessAnalyst"))
        ]);
        var loader = new AgentDefinitionCatalogLoader(new AgentDefinitionCatalogOptions
        {
            RequireCompleteSpecialistCatalogue = false
        });

        var catalog = await loader.LoadAsync(profiles, source);

        catalog.GetAll().Select(x => x.Profile.Id).Should().Equal("business-analyst", "qa-lead");
        catalog.GetRequired("QA-LEAD").Instructions.Role.Should().Be(AgentRole.QaLead);
        catalog.GetRequired("qa-lead").Instructions.ContentFingerprint.Should().HaveLength(64);
    }

    [Fact]
    public async Task LoadAsync_RejectsRoleMismatch()
    {
        var loader = CreateLoader();
        Func<Task> action = async () => await loader.LoadAsync(
            [CreateProfile("qa-lead", AgentRole.QaLead)],
            new TestSource([new("qa.md", Specification("qa-lead", "BusinessAnalyst"))]));

        await action.Should().ThrowAsync<InvalidOperationException>();
    }

    [Fact]
    public async Task LoadAsync_RejectsUnregisteredInstructionAndMissingInstruction()
    {
        var loader = CreateLoader();
        Func<Task> unknown = async () => await loader.LoadAsync(
            [CreateProfile("qa-lead", AgentRole.QaLead)],
            new TestSource([new("other.md", Specification("other", "QaLead"))]));
        Func<Task> missing = async () => await loader.LoadAsync(
            [CreateProfile("qa-lead", AgentRole.QaLead)],
            new TestSource([]));

        await unknown.Should().ThrowAsync<InvalidOperationException>();
        await missing.Should().ThrowAsync<InvalidOperationException>();
    }

    [Fact]
    public async Task LoadAsync_RejectsMalformedAndDuplicateFrontmatter()
    {
        var loader = CreateLoader();
        Func<Task> malformed = async () => await loader.LoadAsync(
            [CreateProfile("qa-lead", AgentRole.QaLead)],
            new TestSource([new("qa.md", "---\nname: qa-lead\nname: qa-lead\nrole: QaLead\n---\n# QA\n")]));
        Func<Task> duplicate = async () => await loader.LoadAsync(
            [CreateProfile("qa-lead", AgentRole.QaLead)],
            new TestSource([
                new("qa-1.md", Specification("qa-lead", "QaLead")),
                new("qa-2.md", Specification("qa-lead", "QaLead"))
            ]));

        await malformed.Should().ThrowAsync<FormatException>();
        await duplicate.Should().ThrowAsync<InvalidOperationException>();
    }

    [Fact]
    public async Task LoadAsync_RequiresCompleteTenProfileCatalogueByDefault()
    {
        var loader = new AgentDefinitionCatalogLoader(new AgentDefinitionCatalogOptions());
        Func<Task> action = async () => await loader.LoadAsync(
            [CreateProfile("qa-lead", AgentRole.QaLead)],
            new TestSource([new("qa.md", Specification("qa-lead", "QaLead"))]));

        await action.Should().ThrowAsync<InvalidOperationException>();
    }

    [Fact]
    public async Task LoadAsync_PropagatesCancellation()
    {
        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();
        var loader = CreateLoader();
        Func<Task> action = async () => await loader.LoadAsync(
            [CreateProfile("qa-lead", AgentRole.QaLead)],
            new TestSource([new("qa.md", Specification("qa-lead", "QaLead"))]),
            cancellation.Token);

        await action.Should().ThrowAsync<OperationCanceledException>();
    }

    private static AgentDefinitionCatalogLoader CreateLoader() =>
        new(new AgentDefinitionCatalogOptions { RequireCompleteSpecialistCatalogue = false });

    private static AgentProfile CreateProfile(string id, AgentRole role) =>
        new(id, id, role, "Test mission.",
            [new AgentResponsibility("responsibility", "Test responsibility.")],
            [new AgentBoundary("boundary", "Test boundary.")]);

    private static string Specification(string id, string role) =>
        $"---\nname: {id}\ndescription: Test specialist.\nrole: {role}\n---\n" +
        "# Specialist\n## Invocation\n## Mandate and ownership\n## You never do\n## Inputs\n" +
        "## Operating procedure\n## Review checklist\n## Stop conditions and escalation\n" +
        "## Output contract\n## QA participation\n## Collaboration and handoff\n" +
        "## Human authority boundary\n## Human counterpart and accountability\n" +
        (role is "QaLead" or "TechnicalProjectManager" ? "## Bounded context requirement\n" : string.Empty) +
        "## Completion criteria\n";

    private sealed class TestSource(IReadOnlyList<AgentSpecificationSourceDocument> documents) : IAgentSpecificationSource
    {
        public ValueTask<IReadOnlyList<AgentSpecificationSourceDocument>> LoadAsync(CancellationToken cancellationToken) =>
            new(documents);
    }
}
