using ArchenaAI.Common.MCP.Models;
using ArchenaAI.Common.MCP.RuntimeProfiles;
using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Approvals;
using ArchenaAI.Common.Semantic.Runtime.Identity;
using FluentAssertions;

namespace ArchenaAI.Common.Kernel.Tests.Runtime.Actions;

public sealed class HumanApprovalServiceTests
{
    [Fact]
    public async Task TryConsumeAsync_WithApprovedMatchingEvidence_ConsumesExactlyOnce()
    {
        var store = new InMemoryApprovalRequestStore();
        var service = CreateService(store, new TestApprovalAuthorityResolver(
            new ApprovalPrincipal { ActorId = "reviewer", AuthorityId = "reviewer-authority", IsAuthorizedApprover = true }));
        var request = CreateRequest();
        var action = CreateAction();
        var identity = CreateIdentity();

        var pending = await service.RequestForExecutionAsync(request, action, identity, CancellationToken.None);
        pending.Status.Should().Be(ApprovalRequestStatus.Pending);

        var approved = await service.ApproveAsync(pending.RequestId, "Reviewed", CancellationToken.None);
        approved.Status.Should().Be(ApprovalRequestStatus.Approved);
        approved.Decision!.ApproverActorId.Should().Be("reviewer");

        var evidence = await service.GetEvidenceAsync(pending.RequestId, CancellationToken.None);
        evidence.Should().NotBeNull();

        var first = await service.TryConsumeAsync(request, action, identity, evidence!, CancellationToken.None);
        var second = await service.TryConsumeAsync(request, action, identity, evidence!, CancellationToken.None);

        first.Should().BeTrue();
        second.Should().BeFalse();
        (await service.GetAsync(pending.RequestId, CancellationToken.None))!.Status
            .Should().Be(ApprovalRequestStatus.Consumed);
    }

    [Fact]
    public async Task TryConsumeAsync_WhenArgumentsChange_RejectsEvidence()
    {
        var store = new InMemoryApprovalRequestStore();
        var service = CreateService(store, new TestApprovalAuthorityResolver(
            new ApprovalPrincipal { ActorId = "reviewer", AuthorityId = "reviewer-authority", IsAuthorizedApprover = true }));
        var request = CreateRequest();
        var action = CreateAction();
        var identity = CreateIdentity();

        var pending = await service.RequestForExecutionAsync(request, action, identity, CancellationToken.None);
        await service.ApproveAsync(pending.RequestId, null, CancellationToken.None);
        var evidence = (await service.GetEvidenceAsync(pending.RequestId, CancellationToken.None))!;

        var changed = request with
        {
            Arguments = new Dictionary<string, object?> { ["repository"] = "different-repository" }
        };

        var consumed = await service.TryConsumeAsync(changed, action, identity, evidence, CancellationToken.None);

        consumed.Should().BeFalse();
        (await service.GetAsync(pending.RequestId, CancellationToken.None))!.Status
            .Should().Be(ApprovalRequestStatus.Approved);
    }

    [Fact]
    public async Task ApproveAsync_WhenRequesterAttemptsSelfApproval_RejectsDecision()
    {
        var store = new InMemoryApprovalRequestStore();
        var service = CreateService(store, new TestApprovalAuthorityResolver(
            new ApprovalPrincipal { ActorId = "requester", AuthorityId = "requester-authority", IsAuthorizedApprover = true }));
        var pending = await service.RequestForExecutionAsync(
            CreateRequest(), CreateAction(), CreateIdentity(), CancellationToken.None);

        var act = () => service.ApproveAsync(pending.RequestId, null, CancellationToken.None).AsTask();

        await act.Should().ThrowAsync<UnauthorizedAccessException>();
        (await service.GetAsync(pending.RequestId, CancellationToken.None))!.Status
            .Should().Be(ApprovalRequestStatus.Pending);
    }

    [Fact]
    public async Task ApproveAsync_WhenPrincipalIsNotAuthorized_RejectsDecision()
    {
        var store = new InMemoryApprovalRequestStore();
        var service = CreateService(store, new TestApprovalAuthorityResolver(
            new ApprovalPrincipal { ActorId = "reviewer", AuthorityId = "reviewer-authority", IsAuthorizedApprover = false }));
        var pending = await service.RequestForExecutionAsync(
            CreateRequest(), CreateAction(), CreateIdentity(), CancellationToken.None);

        var act = () => service.ApproveAsync(pending.RequestId, null, CancellationToken.None).AsTask();

        await act.Should().ThrowAsync<UnauthorizedAccessException>();
    }

    [Fact]
    public void FingerprintProvider_WhenArgumentDictionaryOrderDiffers_ProducesSameFingerprint()
    {
        var provider = new ApprovalRequestFingerprintProvider();
        var first = CreateRequest() with
        {
            Arguments = new Dictionary<string, object?> { ["b"] = 2, ["a"] = 1 }
        };
        var second = CreateRequest() with
        {
            Arguments = new Dictionary<string, object?> { ["a"] = 1, ["b"] = 2 }
        };

        var firstFingerprint = provider.Create(first, CreateAction(), CreateIdentity());
        var secondFingerprint = provider.Create(second, CreateAction(), CreateIdentity());

        firstFingerprint.Hash.Should().Be(secondFingerprint.Hash);
        firstFingerprint.CanonicalPayload.Should().Be(secondFingerprint.CanonicalPayload);
    }

    [Fact]
    public void FingerprintProvider_WhenArgumentContainsUnknownClrObject_RejectsIt()
    {
        var request = CreateRequest() with
        {
            Arguments = new Dictionary<string, object?> { ["payload"] = new UnsupportedPayload() }
        };

        var act = () => new ApprovalRequestFingerprintProvider().Create(request, CreateAction(), CreateIdentity());

        act.Should().Throw<NotSupportedException>();
    }

    private static HumanApprovalService CreateService(
        IApprovalRequestStore store,
        IApprovalAuthorityResolver authorityResolver) =>
        new(store, authorityResolver, new ApprovalRequestFingerprintProvider(), TimeProvider.System);

    private static ActionExecutionRequest CreateRequest() => new()
    {
        ActionName = "repository.write",
        Input = "update repository metadata",
        Arguments = new Dictionary<string, object?> { ["repository"] = "archena" },
        CorrelationId = "corr-a2-test"
    };

    private static ActionGovernanceDescriptor CreateAction() => new()
    {
        ActionId = "repository.write",
        CapabilityId = "repo.write",
        OriginComponent = "Agent",
        TargetComponent = "Repository",
        OriginLayer = "Application",
        TargetLayer = "Application",
        ResponsibilityDomains = new HashSet<string>(StringComparer.Ordinal) { "Architecture" },
        RiskClassification = "High",
        RequiresHumanApproval = true
    };

    private static ActionExecutionIdentity CreateIdentity() => new()
    {
        ActorId = "requester",
        Authority = new AuthorityToken
        {
            TokenId = "authority-requester",
            IssuedTo = "requester",
            IssuedAt = DateTimeOffset.UtcNow.AddMinutes(-1),
            ExpiresAt = DateTimeOffset.UtcNow.AddHours(1),
            Capabilities = [Capabilities.ReadRepository()]
        },
        RuntimeProfile = AnalysisRuntime.Instance
    };

    private sealed class UnsupportedPayload;

    private sealed class TestApprovalAuthorityResolver(ApprovalPrincipal principal) : IApprovalAuthorityResolver
    {
        public ValueTask<ApprovalPrincipal?> ResolveAsync(CancellationToken cancellationToken) =>
            ValueTask.FromResult<ApprovalPrincipal?>(principal);
    }

    private sealed class InMemoryApprovalRequestStore : IApprovalRequestStore
    {
        private readonly Dictionary<string, ApprovalRequest> _requests = new(StringComparer.Ordinal);
        private readonly object _sync = new();

        public ValueTask<ApprovalRequest> CreateOrGetPendingAsync(
            ApprovalRequest request,
            CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            lock (_sync)
            {
                var existing = _requests.Values.FirstOrDefault(candidate =>
                    candidate.Status == ApprovalRequestStatus.Pending
                    && candidate.RequestFingerprint == request.RequestFingerprint
                    && candidate.RequesterActorId == request.RequesterActorId
                    && candidate.CorrelationId == request.CorrelationId);
                if (existing is not null)
                    return ValueTask.FromResult(existing);

                _requests.Add(request.RequestId, request);
                return ValueTask.FromResult(request);
            }
        }

        public ValueTask<ApprovalRequest?> GetAsync(string requestId, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            lock (_sync)
                return ValueTask.FromResult(_requests.GetValueOrDefault(requestId));
        }

        public ValueTask<bool> TryTransitionAsync(
            string requestId,
            long expectedVersion,
            ApprovalRequestStatus targetStatus,
            ApprovalDecision? decision,
            CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            lock (_sync)
            {
                if (!_requests.TryGetValue(requestId, out var current) || current.Version != expectedVersion)
                    return ValueTask.FromResult(false);

                var allowed = (current.Status, targetStatus) switch
                {
                    (ApprovalRequestStatus.Pending, ApprovalRequestStatus.Approved) => decision?.Type == ApprovalDecisionType.Approved,
                    (ApprovalRequestStatus.Pending, ApprovalRequestStatus.Rejected) => decision?.Type == ApprovalDecisionType.Rejected,
                    (ApprovalRequestStatus.Pending, ApprovalRequestStatus.Cancelled) => decision is null,
                    (ApprovalRequestStatus.Pending, ApprovalRequestStatus.Expired) => decision is null,
                    (ApprovalRequestStatus.Approved, ApprovalRequestStatus.Consumed) => decision is not null
                        && current.Decision?.DecisionId == decision.DecisionId,
                    (ApprovalRequestStatus.Approved, ApprovalRequestStatus.Expired) => decision is not null
                        && current.Decision?.DecisionId == decision.DecisionId,
                    _ => false
                };
                if (!allowed)
                    return ValueTask.FromResult(false);

                _requests[requestId] = current with
                {
                    Status = targetStatus,
                    Version = current.Version + 1,
                    Decision = decision ?? current.Decision
                };
                return ValueTask.FromResult(true);
            }
        }
    }
}
