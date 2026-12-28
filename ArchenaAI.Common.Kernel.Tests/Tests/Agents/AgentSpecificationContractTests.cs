using System.Text.RegularExpressions;
using FluentAssertions;

namespace ArchenaAI.Common.Kernel.Tests.Tests.Agents;

public sealed class AgentSpecificationContractTests
{
    private static readonly IReadOnlyDictionary<string, string> ExpectedRoles =
        new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["business-analyst.md"] = "BusinessAnalyst",
            ["qa-lead.md"] = "QaLead",
            ["software-architect.md"] = "SoftwareArchitect",
            ["dba.md"] = "DatabaseAdministrator",
            ["backend-developer.md"] = "BackendDeveloper",
            ["frontend-developer.md"] = "FrontendDeveloper",
            ["fullstack-developer.md"] = "FullstackDeveloper",
            ["ai-engineer.md"] = "AiEngineer",
            ["devops-engineer.md"] = "DevOpsEngineer",
            ["project-manager.md"] = "TechnicalProjectManager"
        };

    private static readonly string[] RequiredSections =
    [
        "# ",
        "## Invocation",
        "## Mandate and ownership",
        "## You never do",
        "## Inputs",
        "## Operating procedure",
        "## Review checklist",
        "## Stop conditions and escalation",
        "## Output contract",
        "## QA participation",
        "## Collaboration and handoff",
        "## Human authority boundary",
        "## Completion criteria"
    ];

    [Fact]
    public void AgentSpecifications_ContainExactlyTheTenApprovedProfiles()
    {
        GetSpecificationFiles()
            .Select(Path.GetFileName)
            .Should()
            .BeEquivalentTo(ExpectedRoles.Keys);
    }

    [Theory]
    [MemberData(nameof(AgentSpecificationFiles))]
    public void AgentSpecification_MapsToItsExpectedTypedRole(string fileName, string expectedRole)
    {
        Regex.IsMatch(ReadSpecification(fileName), $@"(?m)^role: {Regex.Escape(expectedRole)}$")
            .Should()
            .BeTrue($"'{fileName}' must map to AgentRole.{expectedRole}");
    }

    [Theory]
    [MemberData(nameof(AgentSpecificationFiles))]
    public void AgentSpecification_ContainsTheOperationalContract(string fileName, string expectedRole)
    {
        var content = ReadSpecification(fileName);
        foreach (var section in RequiredSections)
        {
            content.Should().Contain(section, $"'{fileName}' must define '{section}'");
        }
        content.Should().Contain("role: " + expectedRole);
    }

    [Theory]
    [MemberData(nameof(AgentSpecificationFiles))]
    public void AgentSpecification_DoesNotDeclareProviderOrToolPermissions(string fileName, string expectedRole)
    {
        var frontmatter = ReadFrontmatter(ReadSpecification(fileName));
        Regex.IsMatch(frontmatter, @"(?im)^(model|provider|tools|permissionMode|hooks|permissions):")
            .Should()
            .BeFalse($"'{fileName}' must remain provider-neutral and must not declare permissions");
        frontmatter.Should().Contain("role: " + expectedRole);
    }

    [Fact]
    public void QaLead_IsReadOnlyAndDefinesDeterministicPullRequestVerdict()
    {
        var content = ReadSpecification("qa-lead.md");
        content.Should().Contain("You are the independent quality reviewer");
        content.Should().Contain("read-only");
        content.Should().Contain("REV-01");
        content.Should().Contain("ID, Severity, File:line, Finding, Proof and Fix");
        content.Should().Contain("PR OK");
        content.Should().Contain("PR blocked");
        content.Should().Contain("You review; you do not implement.");
        content.Should().Contain("human QA Authority");
        content.Should().Contain("paid tier");
        content.Should().Contain("approved application origins");
    }

    [Fact]
    public void ProjectManager_IsAFirstClassSpecialistAndCannotExecuteGitOperationsDirectly()
    {
        var content = ReadSpecification("project-manager.md");
        content.Should().Contain("A3 StructuredTaskContract");
        content.Should().Contain("A4 lifecycle state");
        content.Should().Contain("A1");
        content.Should().Contain("A2");
        content.Should().Contain("never push, merge, rebase");
        content.Should().Contain("Human QA Authority");
        content.Should().Contain("## Bounded context requirement");
        content.Should().Contain("A5 ContextPackage");
    }

    [Fact]
    public void QaLead_RequiresBoundedA5Context()
    {
        var content = ReadSpecification("qa-lead.md");
        content.Should().Contain("## Bounded context requirement");
        content.Should().Contain("A5 ContextPackage");
        content.Should().Contain("scoped A5 context refresh");
    }

    [Theory]
    [MemberData(nameof(AgentSpecificationFiles))]
    public void EverySpecialist_DeclaresAHumanCounterpart(string fileName, string expectedRole)
    {
        var content = ReadSpecification(fileName);
        content.Should().Contain("## Human counterpart and accountability");
        Regex.IsMatch(content, $@"(?m)^role: {Regex.Escape(expectedRole)}$").Should().BeTrue();
    }

    [Fact]
    public void DbaSpecification_ExplicitlyPreservesDatabaseOwnershipBoundary()
    {
        var content = ReadSpecification("dba.md");
        content.Should().Contain("database engineering");
        content.Should().Contain("Backend");
        content.Should().Contain("Data Engineer");
        content.Should().Contain("forward-recovery");
        content.Should().Contain("restore");
    }

    public static IEnumerable<object[]> AgentSpecificationFiles()
    {
        return ExpectedRoles
            .OrderBy(pair => pair.Key, StringComparer.Ordinal)
            .Select(pair => new object[] { pair.Key, pair.Value });
    }

    private static string[] GetSpecificationFiles()
    {
        var directory = Path.Combine(AppContext.BaseDirectory, "AgentSpecifications");
        Directory.Exists(directory).Should().BeTrue("agent specifications must be copied to test output");
        return Directory.GetFiles(directory, "*.md", SearchOption.TopDirectoryOnly);
    }

    private static string ReadSpecification(string fileName)
    {
        var path = Path.Combine(AppContext.BaseDirectory, "AgentSpecifications", fileName);
        File.Exists(path).Should().BeTrue($"'{fileName}' must be present in test output");
        return File.ReadAllText(path);
    }

    private static string ReadFrontmatter(string content)
    {
        var match = Regex.Match(content, @"\A---\s*\r?\n(?<frontmatter>.*?)\r?\n---\s*\r?\n", RegexOptions.Singleline);
        match.Success.Should().BeTrue("each specialist must have a bounded YAML frontmatter block");
        return match.Groups["frontmatter"].Value;
    }
}
