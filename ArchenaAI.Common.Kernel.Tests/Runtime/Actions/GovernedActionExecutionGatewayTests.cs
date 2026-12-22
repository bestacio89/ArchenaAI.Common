using ArchenaAI.Common.MCP.Abstractions;
using ArchenaAI.Common.MCP.Models;
using ArchenaAI.Common.MCP.Policies;
using ArchenaAI.Common.MCP.RuntimeProfiles;
using ArchenaAI.Common.MCP.Tribunals;
using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Auditing;
using ArchenaAI.Common.Semantic.Runtime.Execution;
using ArchenaAI.Common.Semantic.Runtime.Governance;
using ArchenaAI.Common.Semantic.Runtime.Identity;
using FluentAssertions;

namespace ArchenaAI.Common.Kernel.Tests.Runtime.Actions;

public sealed class GovernedActionExecutionGatewayTests
{
    [Fact]
    public async Task ExecuteAsync_WithValidAuthority_ExecutesExactlyOnceAndAudits()
    {
        var action = new TestGovernedAction();
        var registry = new ActionRegistry();
        registry.Register(action);
        var audit = new RecordingAuditSink();
        var gateway = CreateGateway(registry, CreateIdentity(), audit);

        var result = await gateway.ExecuteAsync(CreateRequest(), CancellationToken.None);

        result.Status.Should().Be(ActionExecutionStatus.Succeeded);
        result.Output.Should().Be("executed");
        action.InvocationCount.Should().Be(1);
        audit.Records.Should().Contain(record => record.EventName == "ActionAuthorized");
        audit.Records.Should().Contain(record => record.EventName == "ActionCompleted");
    }

    [Fact]
    public async Task ExecuteAsync_WhenActionHasNoGovernanceMetadata_DeniesWithoutInvocation()
    {
        var action = new LegacyTestAction();
        var registry = new ActionRegistry();
        registry.Register(action);
        var gateway = CreateGateway(registry, CreateIdentity(), new RecordingAuditSink());

        var result = await gateway.ExecuteAsync(CreateRequest(), CancellationToken.None);

        result.Status.Should().Be(ActionExecutionStatus.Denied);
        result.ErrorCode.Should().Be("ACTION_GOVERNANCE_METADATA_MISSING");
        action.InvocationCount.Should().Be(0);
    }

    [Fact]
    public async Task ExecuteAsync_WhenAuthorityDoesNotGrantCapability_DeniesWithoutInvocation()
    {
        var action = new TestGovernedAction();
        var registry = new ActionRegistry();
        registry.Register(action);
        var identity = CreateIdentity(capabilities: [Capabilities.ReadMetadata()]);
        var gateway = CreateGateway(registry, identity, new RecordingAuditSink());

        var result = await gateway.ExecuteAsync(CreateRequest(), CancellationToken.None);

        result.Status.Should().Be(ActionExecutionStatus.Denied);
        result.ErrorCode.Should().Be("MCP_GOVERNANCE_DENIED");
        action.InvocationCount.Should().Be(0);
    }

    [Fact]
    public async Task ExecuteAsync_WhenProfileDoesNotAllowCapability_DeniesWithoutInvocation()
    {
        var action = new TestGovernedAction();
        var registry = new ActionRegistry();
        registry.Register(action);
        var identity = CreateIdentity(profile: new McpRuntimeProfile
        {
            Name = "EmptyProfile",
            AllowedCapabilities = [],
            EnabledRuleIds = [],
            Budget = ExecutionBudget.ReadOnly(),
            DenyThreshold = GovernanceSeverity.Critical
        });
        var gateway = CreateGateway(registry, identity, new RecordingAuditSink());

        var result = await gateway.ExecuteAsync(CreateRequest(), CancellationToken.None);

        result.Status.Should().Be(ActionExecutionStatus.Denied);
        action.InvocationCount.Should().Be(0);
    }

    [Fact]
    public async Task ExecuteAsync_WhenAuthorityIsRevocableAndNoRevocationStoreExists_Denies()
    {
        var action = new TestGovernedAction();
        var registry = new ActionRegistry();
        registry.Register(action);
        var identity = CreateIdentity(revocable: true);
        var gateway = CreateGateway(
            registry,
            identity,
            new RecordingAuditSink(),
            revocationValidator: new FailClosedAuthorityRevocationValidator());

        var result = await gateway.ExecuteAsync(CreateRequest(), CancellationToken.None);

        result.Status.Should().Be(ActionExecutionStatus.Denied);
        result.ErrorCode.Should().Be("AUTHORITY_REVOKED_OR_UNVERIFIABLE");
        action.InvocationCount.Should().Be(0);
    }

    [Fact]
    public async Task ExecuteAsync_WhenActionRequiresHumanApprovalAndNoApprovalValidatorExists_Denies()
    {
        var action = new TestGovernedAction(requiresApproval: true);
        var registry = new ActionRegistry();
        registry.Register(action);
        var gateway = CreateGateway(
            registry,
            CreateIdentity(),
            new RecordingAuditSink(),
            approvalValidator: new DenyUnconfiguredActionApprovalEvidenceValidator());

        var result = await gateway.ExecuteAsync(CreateRequest(), CancellationToken.None);

        result.Status.Should().Be(ActionExecutionStatus.ApprovalRequired);
        result.ErrorCode.Should().Be("HUMAN_APPROVAL_REQUIRED");
        action.InvocationCount.Should().Be(0);
    }

    [Fact]
    public async Task ExecuteAsync_WhenApprovalIsPending_ReturnsRequestIdWithoutInvocation()
    {
        var action = new TestGovernedAction(requiresApproval: true);
        var registry = new ActionRegistry();
        registry.Register(action);
        var audit = new RecordingAuditSink();
        var gateway = CreateGateway(
            registry,
            CreateIdentity(),
            audit,
            approvalValidator: new PendingApprovalValidator());

        var result = await gateway.ExecuteAsync(CreateRequest(), CancellationToken.None);

        result.Status.Should().Be(ActionExecutionStatus.ApprovalRequired);
        result.ApprovalRequestId.Should().Be("approval-request-123");
        action.InvocationCount.Should().Be(0);
        audit.Records.Should().Contain(record => record.ApprovalRequestId == "approval-request-123");
    }

    [Fact]
    public async Task ExecuteAsync_WhenAuthorizationAuditFails_DoesNotInvokeAction()
    {
        var action = new TestGovernedAction();
        var registry = new ActionRegistry();
        registry.Register(action);
        var gateway = CreateGateway(
            registry,
            CreateIdentity(),
            new FailingAuditSink());

        var result = await gateway.ExecuteAsync(CreateRequest(), CancellationToken.None);

        result.Status.Should().Be(ActionExecutionStatus.Failed);
        result.ErrorCode.Should().Be("PRE_EXECUTION_AUDIT_FAILED");
        action.InvocationCount.Should().Be(0);
    }

    [Fact]
    public async Task ExecuteAsync_WhenActionThrows_ReturnsFailureWithoutRetrying()
    {
        var action = new TestGovernedAction(throwOnInvoke: true);
        var registry = new ActionRegistry();
        registry.Register(action);
        var gateway = CreateGateway(registry, CreateIdentity(), new RecordingAuditSink());

        var result = await gateway.ExecuteAsync(CreateRequest(), CancellationToken.None);

        result.Status.Should().Be(ActionExecutionStatus.Failed);
        result.ErrorCode.Should().Be("ACTION_EXECUTION_FAILED");
        action.InvocationCount.Should().Be(1);
    }

    [Fact]
    public async Task ExecuteAsync_WhenCancelledBeforeExecution_DoesNotInvokeAction()
    {
        var action = new TestGovernedAction();
        var registry = new ActionRegistry();
        registry.Register(action);
        var gateway = CreateGateway(registry, CreateIdentity(), new RecordingAuditSink());
        using var cancellation = new CancellationTokenSource();
        await cancellation.CancelAsync();

        var act = () => gateway.ExecuteAsync(CreateRequest(), cancellation.Token).AsTask();

        await act.Should().ThrowAsync<OperationCanceledException>();
        action.InvocationCount.Should().Be(0);
    }

    [Fact]
    public void Register_WhenActionNameAlreadyExists_RejectsReplacement()
    {
        var registry = new ActionRegistry();
        registry.Register(new TestGovernedAction());

        var act = () => registry.Register(new TestGovernedAction());

        act.Should().Throw<InvalidOperationException>();
    }

    [Fact]
    public void Register_WhenRiskClassificationIsUnclassified_RejectsAction()
    {
        var registry = new ActionRegistry();
        var action = new TestGovernedAction(riskClassification: "Unclassified");

        var act = () => registry.Register(action);

        act.Should().Throw<ArgumentException>();
    }

    private static GovernedActionExecutionGateway CreateGateway(
        ActionRegistry registry,
        ActionExecutionIdentity identity,
        IActionExecutionAuditSink auditSink,
        IAuthorityRevocationValidator? revocationValidator = null,
        IActionApprovalEvidenceValidator? approvalValidator = null) =>
        new(
            registry,
            new TestIdentityResolver(identity),
            new RuntimeTribunal([new CapabilityAuthorizationEvaluator(), new BoundaryComplianceEvaluator()]),
            revocationValidator ?? new AllowRevocationValidator(),
            approvalValidator ?? new AllowApprovalValidator(),
            auditSink,
            TimeProvider.System);

    private static ActionExecutionRequest CreateRequest() =>
        new()
        {
            ActionName = "repository.read",
            Input = "inspect repository",
            Arguments = new Dictionary<string, object?>(),
            CorrelationId = "corr-a1-test"
        };

    private static ActionExecutionIdentity CreateIdentity(
        IReadOnlyCollection<Capability>? capabilities = null,
        bool revocable = false,
        McpRuntimeProfile? profile = null) =>
        new()
        {
            ActorId = "test-actor",
            AgentId = "test-agent",
            Authority = new AuthorityToken
            {
                TokenId = "token-a1",
                IssuedTo = "test-actor",
                IssuedAt = DateTimeOffset.UtcNow.AddMinutes(-1),
                ExpiresAt = DateTimeOffset.UtcNow.AddHours(1),
                Revocable = revocable,
                Capabilities = capabilities ?? [Capabilities.ReadRepository()]
            },
            RuntimeProfile = profile ?? AnalysisRuntime.Instance
        };

    private sealed class TestIdentityResolver(ActionExecutionIdentity identity)
        : IActionExecutionIdentityResolver
    {
        public ValueTask<ActionExecutionIdentity?> ResolveAsync(
            ActionExecutionRequest request,
            CancellationToken cancellationToken) =>
            ValueTask.FromResult<ActionExecutionIdentity?>(identity);
    }

    private sealed class AllowRevocationValidator : IAuthorityRevocationValidator
    {
        public ValueTask<bool> IsRevokedAsync(IAuthorityToken authority, CancellationToken cancellationToken) =>
            ValueTask.FromResult(false);
    }

    private sealed class AllowApprovalValidator : IActionApprovalEvidenceValidator
    {
        public ValueTask<ArchenaAI.Common.Semantic.Runtime.Approvals.ApprovalValidationResult> ValidateAsync(
            ActionExecutionRequest request,
            ActionGovernanceDescriptor action,
            ActionExecutionIdentity identity,
            CancellationToken cancellationToken) =>
            ValueTask.FromResult(new ArchenaAI.Common.Semantic.Runtime.Approvals.ApprovalValidationResult
            {
                IsApprovedAndConsumed = true
            });
    }

    private sealed class PendingApprovalValidator : IActionApprovalEvidenceValidator
    {
        public ValueTask<ArchenaAI.Common.Semantic.Runtime.Approvals.ApprovalValidationResult> ValidateAsync(
            ActionExecutionRequest request,
            ActionGovernanceDescriptor action,
            ActionExecutionIdentity identity,
            CancellationToken cancellationToken) =>
            ValueTask.FromResult(new ArchenaAI.Common.Semantic.Runtime.Approvals.ApprovalValidationResult
            {
                IsApprovedAndConsumed = false,
                ApprovalRequestId = "approval-request-123",
                ErrorCode = "HUMAN_APPROVAL_REQUIRED",
                ErrorMessage = "Human approval is pending."
            });
    }

    private sealed class RecordingAuditSink : IActionExecutionAuditSink
    {
        public List<ActionExecutionAuditRecord> Records { get; } = [];

        public ValueTask WriteAsync(ActionExecutionAuditRecord record, CancellationToken cancellationToken)
        {
            Records.Add(record);
            return ValueTask.CompletedTask;
        }
    }

    private sealed class FailingAuditSink : IActionExecutionAuditSink
    {
        public ValueTask WriteAsync(ActionExecutionAuditRecord record, CancellationToken cancellationToken) =>
            ValueTask.FromException(new InvalidOperationException("audit unavailable"));
    }

    private sealed class TestGovernedAction(bool requiresApproval = false, bool throwOnInvoke = false, string riskClassification = "ReadOnly")
        : IGovernedAction
    {
        public int InvocationCount { get; private set; }
        public string Name => "repository.read";
        public ActionDescriptor Descriptor { get; } =
            new("repository.read", "Read repository metadata", new Dictionary<string, string>());
        public ActionGovernanceDescriptor Governance { get; } = new()
        {
            ActionId = "repository.read",
            CapabilityId = "repo.read",
            OriginComponent = "Agent",
            TargetComponent = "Repository",
            OriginLayer = "Application",
            TargetLayer = "Application",
            ResponsibilityDomains = new HashSet<string>(StringComparer.Ordinal) { "Architecture" },
            RiskClassification = riskClassification,
            RequiresHumanApproval = requiresApproval
        };

        public Task<object?> ExecuteAsync(IActionContext context, CancellationToken cancellationToken)
        {
            InvocationCount++;
            if (throwOnInvoke)
                throw new InvalidOperationException("action failed");
            return Task.FromResult<object?>("executed");
        }
    }

    private sealed class LegacyTestAction : IAction
    {
        public int InvocationCount { get; private set; }
        public string Name => "repository.read";
        public ActionDescriptor Descriptor { get; } =
            new("repository.read", "Legacy action", new Dictionary<string, string>());

        public Task<object?> ExecuteAsync(IActionContext context, CancellationToken cancellationToken)
        {
            InvocationCount++;
            return Task.FromResult<object?>("legacy");
        }
    }
}
