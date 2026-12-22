using ArchenaAI.Common.MCP.Abstractions;
using ArchenaAI.Common.MCP.Models;
using ArchenaAI.Common.MCP.Policies;
using ArchenaAI.Common.MCP.Tribunals;
using FluentAssertions;

namespace ArchenaAI.Common.Kernel.Tests.Runtime.Actions;

public sealed class RuntimeTribunalMandatoryAuthorizationTests
{
    [Fact]
    public void Evaluate_WhenProfileOmitsSecurityRule_StillEvaluatesAuthorityGrant()
    {
        var authority = new AuthorityToken
        {
            TokenId = "token",
            IssuedTo = "actor",
            IssuedAt = DateTimeOffset.UtcNow.AddMinutes(-1),
            ExpiresAt = DateTimeOffset.UtcNow.AddHours(1),
            Capabilities = [Capabilities.ReadRepository()]
        };
        var profile = new McpRuntimeProfile
        {
            Name = "NoOptionalRules",
            EnabledRuleIds = [],
            AllowedCapabilities = [Capabilities.ReadRepository()],
            Budget = ExecutionBudget.ReadOnly(),
            DenyThreshold = GovernanceSeverity.Critical
        };
        var action = new TestRuntimeActionDescriptor();

        var result = new RuntimeTribunal([new CapabilityAuthorizationEvaluator()])
            .Evaluate(action, authority, profile);

        result.RuleResults.Should().ContainSingle(rule => rule.RuleId == "AEG-SEC-AUTH001" && rule.IsCompliant);
    }

    [Fact]
    public void Evaluate_WhenMandatoryEvaluatorIsMissing_FailsClosed()
    {
        var authority = new AuthorityToken
        {
            TokenId = "token",
            IssuedTo = "actor",
            IssuedAt = DateTimeOffset.UtcNow.AddMinutes(-1),
            ExpiresAt = DateTimeOffset.UtcNow.AddHours(1),
            Capabilities = [Capabilities.ReadRepository()]
        };
        var profile = new McpRuntimeProfile
        {
            Name = "NoOptionalRules",
            EnabledRuleIds = [],
            AllowedCapabilities = [Capabilities.ReadRepository()],
            Budget = ExecutionBudget.ReadOnly(),
            DenyThreshold = GovernanceSeverity.Critical
        };

        var result = new RuntimeTribunal([])
            .Evaluate(new TestRuntimeActionDescriptor(), authority, profile);

        result.RuleResults.Should().ContainSingle(rule =>
            rule.RuleId == "AEG-SEC-AUTH001" && !rule.IsCompliant);
        result.IsAllowed(profile.DenyThreshold).Should().BeFalse();
    }

    private sealed class TestRuntimeActionDescriptor : IRuntimeActionDescriptor
    {
        public string ActionId => "repository.read";
        public string OriginComponent => "Agent";
        public string TargetComponent => "Repository";
        public string OriginLayer => "Application";
        public string TargetLayer => "Application";
        public string CapabilityId => "repo.read";
        public IReadOnlySet<string> ResponsibilityDomains { get; } =
            new HashSet<string>(StringComparer.Ordinal) { "Architecture" };
        public RuntimeExecutionContext Context { get; } = new()
        {
            CorrelationId = "corr-tribunal-test",
            CallingAgent = "test-agent"
        };
    }
}
