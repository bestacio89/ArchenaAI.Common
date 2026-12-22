using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Identity;

namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>Implements the approval lifecycle over a host-provided atomic durable ledger.</summary>
public sealed class HumanApprovalService : IHumanApprovalService
{
    private readonly IApprovalRequestStore _store;
    private readonly IApprovalAuthorityResolver _authorityResolver;
    private readonly IApprovalRequestFingerprintProvider _fingerprintProvider;
    private readonly TimeProvider _timeProvider;
    private readonly TimeSpan _requestLifetime;

    public HumanApprovalService(
        IApprovalRequestStore store,
        IApprovalAuthorityResolver authorityResolver,
        IApprovalRequestFingerprintProvider fingerprintProvider,
        TimeProvider timeProvider)
    {
        _store = store ?? throw new ArgumentNullException(nameof(store));
        _authorityResolver = authorityResolver ?? throw new ArgumentNullException(nameof(authorityResolver));
        _fingerprintProvider = fingerprintProvider ?? throw new ArgumentNullException(nameof(fingerprintProvider));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        _requestLifetime = TimeSpan.FromMinutes(15);
    }

    public async ValueTask<ApprovalRequest> RequestForExecutionAsync(
        ActionExecutionRequest request,
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(action);
        ArgumentNullException.ThrowIfNull(identity);
        cancellationToken.ThrowIfCancellationRequested();

        var fingerprint = _fingerprintProvider.Create(request, action, identity);
        var now = _timeProvider.GetUtcNow();
        var proposed = new ApprovalRequest
        {
            RequestId = Guid.NewGuid().ToString("N"),
            ActionId = action.ActionId,
            CapabilityId = action.CapabilityId,
            RequesterActorId = identity.ActorId,
            CorrelationId = request.CorrelationId,
            AuthorityTokenId = identity.Authority.TokenId,
            RequestFingerprint = fingerprint.Hash,
            CanonicalRequest = fingerprint.CanonicalPayload,
            RequestedAt = now,
            ExpiresAt = now.Add(_requestLifetime),
            Status = ApprovalRequestStatus.Pending,
            Version = 0
        };

        return await _store.CreateOrGetPendingAsync(proposed, cancellationToken).ConfigureAwait(false);
    }

    public async ValueTask<ApprovalRequest?> GetAsync(string requestId, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(requestId);
        cancellationToken.ThrowIfCancellationRequested();
        var request = await _store.GetAsync(requestId, cancellationToken).ConfigureAwait(false);
        if (request is null
            || request.ExpiresAt > _timeProvider.GetUtcNow()
            || request.Status is not (ApprovalRequestStatus.Pending or ApprovalRequestStatus.Approved))
            return request;

        await _store.TryTransitionAsync(
            request.RequestId, request.Version, ApprovalRequestStatus.Expired,
            request.Decision, cancellationToken).ConfigureAwait(false);
        return await _store.GetAsync(requestId, cancellationToken).ConfigureAwait(false);
    }

    public ValueTask<ApprovalRequest> ApproveAsync(string requestId, string? reason, CancellationToken cancellationToken) =>
        DecideAsync(requestId, ApprovalDecisionType.Approved, reason, cancellationToken);

    public ValueTask<ApprovalRequest> RejectAsync(string requestId, string? reason, CancellationToken cancellationToken) =>
        DecideAsync(requestId, ApprovalDecisionType.Rejected, reason, cancellationToken);

    public async ValueTask<ApprovalRequest> CancelAsync(string requestId, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(requestId);
        var principal = await ResolvePrincipalAsync(cancellationToken).ConfigureAwait(false);
        var request = await GetRequiredAsync(requestId, cancellationToken).ConfigureAwait(false);
        if (!string.Equals(principal.ActorId, request.RequesterActorId, StringComparison.Ordinal))
            throw new UnauthorizedAccessException("Only the requesting actor may cancel a pending approval.");
        if (request.Status != ApprovalRequestStatus.Pending)
            throw new InvalidOperationException($"Approval request '{requestId}' is not pending.");
        if (!await _store.TryTransitionAsync(
            requestId, request.Version, ApprovalRequestStatus.Cancelled, null, cancellationToken).ConfigureAwait(false))
            throw new InvalidOperationException("The approval request changed concurrently; reload it before retrying.");
        return await GetRequiredAsync(requestId, cancellationToken).ConfigureAwait(false);
    }

    public async ValueTask<ApprovalEvidence?> GetEvidenceAsync(string requestId, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(requestId);
        var request = await GetAsync(requestId, cancellationToken).ConfigureAwait(false);
        if (request?.Status != ApprovalRequestStatus.Approved || request.Decision?.Type != ApprovalDecisionType.Approved)
            return null;
        return new ApprovalEvidence
        {
            RequestId = request.RequestId,
            DecisionId = request.Decision.DecisionId,
            RequestFingerprint = request.RequestFingerprint
        };
    }

    public async ValueTask<bool> TryConsumeAsync(
        ActionExecutionRequest request,
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity,
        ApprovalEvidence evidence,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(action);
        ArgumentNullException.ThrowIfNull(identity);
        ArgumentNullException.ThrowIfNull(evidence);
        cancellationToken.ThrowIfCancellationRequested();

        var fingerprint = _fingerprintProvider.Create(request, action, identity);
        if (!string.Equals(fingerprint.Hash, evidence.RequestFingerprint, StringComparison.Ordinal))
            return false;

        var stored = await GetAsync(evidence.RequestId, cancellationToken).ConfigureAwait(false);
        if (stored is null
            || stored.Status != ApprovalRequestStatus.Approved
            || stored.Decision is null
            || stored.Decision.Type != ApprovalDecisionType.Approved
            || string.Equals(stored.Decision.ApproverActorId, stored.RequesterActorId, StringComparison.Ordinal))
            return false;

        var matches = string.Equals(stored.Decision.DecisionId, evidence.DecisionId, StringComparison.Ordinal)
            && string.Equals(stored.RequestFingerprint, fingerprint.Hash, StringComparison.Ordinal)
            && string.Equals(stored.ActionId, action.ActionId, StringComparison.Ordinal)
            && string.Equals(stored.CapabilityId, action.CapabilityId, StringComparison.Ordinal)
            && string.Equals(stored.RequesterActorId, identity.ActorId, StringComparison.Ordinal)
            && string.Equals(stored.CorrelationId, request.CorrelationId, StringComparison.Ordinal)
            && string.Equals(stored.AuthorityTokenId, identity.Authority.TokenId, StringComparison.Ordinal);
        if (!matches || stored.ExpiresAt <= _timeProvider.GetUtcNow())
            return false;

        return await _store.TryTransitionAsync(
            stored.RequestId, stored.Version, ApprovalRequestStatus.Consumed, stored.Decision, cancellationToken)
            .ConfigureAwait(false);
    }

    private async ValueTask<ApprovalRequest> DecideAsync(
        string requestId, ApprovalDecisionType decisionType, string? reason, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(requestId);
        var principal = await ResolvePrincipalAsync(cancellationToken).ConfigureAwait(false);
        if (!principal.IsAuthorizedApprover)
            throw new UnauthorizedAccessException("The resolved human principal is not authorized to decide approval requests.");

        var request = await GetRequiredAsync(requestId, cancellationToken).ConfigureAwait(false);
        if (string.Equals(principal.ActorId, request.RequesterActorId, StringComparison.Ordinal))
            throw new UnauthorizedAccessException("Self-approval and self-rejection are prohibited.");
        if (request.Status != ApprovalRequestStatus.Pending)
            throw new InvalidOperationException($"Approval request '{requestId}' is not pending.");

        var decision = new ApprovalDecision
        {
            DecisionId = Guid.NewGuid().ToString("N"),
            RequestId = requestId,
            ApproverActorId = principal.ActorId,
            ApproverAuthorityId = principal.AuthorityId,
            Type = decisionType,
            DecidedAt = _timeProvider.GetUtcNow(),
            Reason = reason
        };
        var target = decisionType == ApprovalDecisionType.Approved
            ? ApprovalRequestStatus.Approved
            : ApprovalRequestStatus.Rejected;

        if (!await _store.TryTransitionAsync(
            requestId, request.Version, target, decision, cancellationToken).ConfigureAwait(false))
            throw new InvalidOperationException("The approval request changed concurrently or expired; reload it before retrying.");
        return await GetRequiredAsync(requestId, cancellationToken).ConfigureAwait(false);
    }

    private async ValueTask<ApprovalPrincipal> ResolvePrincipalAsync(CancellationToken cancellationToken)
    {
        var principal = await _authorityResolver.ResolveAsync(cancellationToken).ConfigureAwait(false);
        if (principal is null || string.IsNullOrWhiteSpace(principal.ActorId)
            || string.IsNullOrWhiteSpace(principal.AuthorityId))
            throw new UnauthorizedAccessException("A trusted human approval principal could not be resolved.");
        return principal;
    }

    private async ValueTask<ApprovalRequest> GetRequiredAsync(string requestId, CancellationToken cancellationToken) =>
        await GetAsync(requestId, cancellationToken).ConfigureAwait(false)
        ?? throw new KeyNotFoundException($"Approval request '{requestId}' was not found.");
}
