using ArchenaAI.Common.MCP.Models;
using ArchenaAI.Common.MCP.Tribunals;
using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Approvals;
using ArchenaAI.Common.Semantic.Runtime.Auditing;
using ArchenaAI.Common.Semantic.Runtime.Governance;
using ArchenaAI.Common.Semantic.Runtime.Identity;

namespace ArchenaAI.Common.Semantic.Runtime.Execution;

/// <summary>Enforces trusted identity, authority, profile, approval and MCP policy checks before invoking an action once.</summary>
public sealed class GovernedActionExecutionGateway : IActionExecutionGateway
{
    private const string MandatoryAuthorityRuleId = "AEG-SEC-AUTH001";
    private readonly ActionRegistry _actions;
    private readonly IActionExecutionIdentityResolver _identityResolver;
    private readonly RuntimeTribunal _tribunal;
    private readonly IAuthorityRevocationValidator _revocationValidator;
    private readonly IActionApprovalEvidenceValidator _approvalValidator;
    private readonly IActionExecutionAuditSink _auditSink;
    private readonly TimeProvider _timeProvider;

    public GovernedActionExecutionGateway(
        ActionRegistry actions,
        IActionExecutionIdentityResolver identityResolver,
        RuntimeTribunal tribunal,
        IAuthorityRevocationValidator revocationValidator,
        IActionApprovalEvidenceValidator approvalValidator,
        IActionExecutionAuditSink auditSink,
        TimeProvider timeProvider)
    {
        _actions = actions ?? throw new ArgumentNullException(nameof(actions));
        _identityResolver = identityResolver ?? throw new ArgumentNullException(nameof(identityResolver));
        _tribunal = tribunal ?? throw new ArgumentNullException(nameof(tribunal));
        _revocationValidator = revocationValidator ?? throw new ArgumentNullException(nameof(revocationValidator));
        _approvalValidator = approvalValidator ?? throw new ArgumentNullException(nameof(approvalValidator));
        _auditSink = auditSink ?? throw new ArgumentNullException(nameof(auditSink));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
    }

    public async ValueTask<ActionExecutionResult> ExecuteAsync(
        ActionExecutionRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.ActionName)
            || string.IsNullOrWhiteSpace(request.CorrelationId)
            || request.Input is null
            || request.Arguments is null)
            return Invalid(request, "The action request is incomplete.");

        cancellationToken.ThrowIfCancellationRequested();

        if (!_actions.TryGetGovernanceDescriptor(request.ActionName, out var descriptor)
            || descriptor is null
            || !IsValid(descriptor, request.ActionName))
        {
            return await DenyAsync(request, null, ActionExecutionStatus.Denied,
                "ACTION_GOVERNANCE_METADATA_MISSING",
                "The action is not registered with complete governance metadata.",
                cancellationToken).ConfigureAwait(false);
        }

        ActionExecutionIdentity? identity;
        try
        {
            identity = await _identityResolver.ResolveAsync(request, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception exception)
        {
            return await DenyAsync(request, null, ActionExecutionStatus.Denied,
                "EXECUTION_IDENTITY_RESOLUTION_FAILED",
                $"Trusted execution identity could not be resolved: {exception.Message}",
                cancellationToken).ConfigureAwait(false);
        }

        if (identity is null
            || string.IsNullOrWhiteSpace(identity.ActorId)
            || identity.Authority is null
            || identity.RuntimeProfile is null
            || !string.Equals(identity.ActorId, identity.Authority.IssuedTo, StringComparison.Ordinal))
        {
            return await DenyAsync(request, identity?.ActorId, ActionExecutionStatus.Denied,
                "EXECUTION_IDENTITY_INVALID",
                "A valid trusted actor, matching authority token and runtime profile are required.",
                cancellationToken).ConfigureAwait(false);
        }

        var now = _timeProvider.GetUtcNow();
        if (identity.Authority.IssuedAt > now || identity.Authority.ExpiresAt <= now)
        {
            return await DenyAsync(request, identity.ActorId, ActionExecutionStatus.Denied,
                "AUTHORITY_NOT_CURRENT", "The authority token is not currently valid.",
                cancellationToken).ConfigureAwait(false);
        }

        bool revoked;
        try
        {
            revoked = await _revocationValidator.IsRevokedAsync(identity.Authority, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception exception)
        {
            return await DenyAsync(request, identity.ActorId, ActionExecutionStatus.Denied,
                "AUTHORITY_REVOCATION_CHECK_FAILED",
                $"Authority revocation status could not be established: {exception.Message}",
                cancellationToken).ConfigureAwait(false);
        }

        if (revoked)
        {
            return await DenyAsync(request, identity.ActorId, ActionExecutionStatus.Denied,
                "AUTHORITY_REVOKED_OR_UNVERIFIABLE",
                "The authority token is revoked or its revocation status cannot be verified.",
                cancellationToken).ConfigureAwait(false);
        }

        var runtimeContext = new RuntimeExecutionContext
        {
            CorrelationId = request.CorrelationId,
            CallingAgent = identity.AgentId,
            RequestedAt = now
        };
        var runtimeDescriptor = new RuntimeActionDescriptor(descriptor, runtimeContext);
        var governance = _tribunal.Evaluate(runtimeDescriptor, identity.Authority, identity.RuntimeProfile);

        var profileAllowsCapability = identity.RuntimeProfile.AllowedCapabilities.Any(capability =>
            string.Equals(capability.Id, descriptor.CapabilityId, StringComparison.Ordinal));
        var mandatoryAuthorityResult = governance.RuleResults.FirstOrDefault(rule =>
            string.Equals(rule.RuleId, MandatoryAuthorityRuleId, StringComparison.Ordinal));

        if (!profileAllowsCapability
            || mandatoryAuthorityResult is null
            || !mandatoryAuthorityResult.IsCompliant
            || !governance.IsAllowed(identity.RuntimeProfile.DenyThreshold))
        {
            var violations = string.Join("; ", governance.RuleResults
                .Where(rule => !rule.IsCompliant)
                .Select(rule => $"{rule.RuleId}: {rule.Message}"));
            return await DenyAsync(request, identity.ActorId, ActionExecutionStatus.Denied,
                "MCP_GOVERNANCE_DENIED",
                string.IsNullOrWhiteSpace(violations)
                    ? "The mandatory profile or authority checks did not pass."
                    : violations,
                cancellationToken).ConfigureAwait(false);
        }

        var capability = identity.Authority.Capabilities.FirstOrDefault(candidate =>
            string.Equals(candidate.Id, descriptor.CapabilityId, StringComparison.Ordinal));
        var approvalRequired = descriptor.RequiresHumanApproval
            || capability?.Constraints.RequiresHumanApproval == true;

        if (approvalRequired)
        {
            ApprovalValidationResult approval;
            try
            {
                approval = await _approvalValidator.ValidateAsync(
                    request, descriptor, identity, cancellationToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception exception)
            {
                return await DenyAsync(request, identity.ActorId, ActionExecutionStatus.ApprovalRequired,
                    "APPROVAL_VALIDATION_FAILED",
                    $"Required approval could not be validated: {exception.Message}",
                    cancellationToken).ConfigureAwait(false);
            }

            if (!approval.IsApprovedAndConsumed)
            {
                var status = string.Equals(
                    approval.ErrorCode, "HUMAN_APPROVAL_REQUIRED", StringComparison.Ordinal)
                    ? ActionExecutionStatus.ApprovalRequired
                    : ActionExecutionStatus.Denied;
                var denied = await DenyAsync(
                    request, identity.ActorId, status,
                    approval.ErrorCode ?? "APPROVAL_VALIDATION_FAILED",
                    approval.ErrorMessage ?? "A valid, unused human approval is required.",
                    cancellationToken,
                    approval.ApprovalRequestId).ConfigureAwait(false);
                return denied with { ApprovalRequestId = approval.ApprovalRequestId };
            }
        }

        try
        {
            await _auditSink.WriteAsync(
                CreateAudit(request, identity.ActorId, "ActionAuthorized",
                    ActionExecutionStatus.Succeeded, "Governance and approval checks passed.",
                    identity, descriptor),
                cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) { throw; }
        catch (Exception exception)
        {
            return new ActionExecutionResult
            {
                Status = ActionExecutionStatus.Failed,
                ActionName = request.ActionName,
                CorrelationId = request.CorrelationId,
                ErrorCode = "PRE_EXECUTION_AUDIT_FAILED",
                ErrorMessage = $"Execution was not started because the authorization audit could not be recorded: {exception.Message}",
                AuditRecorded = false
            };
        }

        try
        {
            cancellationToken.ThrowIfCancellationRequested();
        }
        catch (OperationCanceledException)
        {
            await TryWriteOutcomeAsync(request, identity.ActorId, "ActionCancelledBeforeInvocation",
                ActionExecutionStatus.Failed, "Execution was cancelled before action invocation.",
                CancellationToken.None, identity, descriptor).ConfigureAwait(false);
            throw;
        }

        object? output;
        try
        {
            var actionContext = new ActionContext(
                request.Input,
                request.Arguments.ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal),
                identity.AgentId,
                request.CorrelationId);
            output = await _actions.ExecuteAuthorizedAsync(
                request.ActionName, actionContext, new ActionExecutionPermit(request.ActionName), cancellationToken)
                .ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            await TryWriteOutcomeAsync(request, identity.ActorId, "ActionCancelled",
                ActionExecutionStatus.Failed, "Action execution observed cancellation; side-effect completion may require reconciliation.",
                CancellationToken.None, identity, descriptor).ConfigureAwait(false);
            throw;
        }
        catch (Exception exception)
        {
            await TryWriteOutcomeAsync(request, identity.ActorId, "ActionFailed",
                ActionExecutionStatus.Failed, exception.Message,
                CancellationToken.None, identity, descriptor).ConfigureAwait(false);
            return new ActionExecutionResult
            {
                Status = ActionExecutionStatus.Failed,
                ActionName = request.ActionName,
                CorrelationId = request.CorrelationId,
                ErrorCode = "ACTION_EXECUTION_FAILED",
                ErrorMessage = exception.Message
            };
        }

        var auditRecorded = await TryWriteOutcomeAsync(
            request, identity.ActorId, "ActionCompleted", ActionExecutionStatus.Succeeded,
            "Action execution completed.", CancellationToken.None, identity, descriptor).ConfigureAwait(false);

        return new ActionExecutionResult
        {
            Status = ActionExecutionStatus.Succeeded,
            ActionName = request.ActionName,
            CorrelationId = request.CorrelationId,
            Output = output,
            AuditRecorded = auditRecorded,
            ErrorCode = auditRecorded ? null : "POST_EXECUTION_AUDIT_FAILED",
            ErrorMessage = auditRecorded ? null : "The action completed, but its final audit event could not be recorded."
        };
    }

    private async ValueTask<ActionExecutionResult> DenyAsync(
        ActionExecutionRequest request, string? actorId, ActionExecutionStatus status,
        string errorCode, string errorMessage, CancellationToken cancellationToken,
        string? approvalRequestId = null)
    {
        var auditRecorded = await TryWriteOutcomeAsync(
            request, actorId,
            status == ActionExecutionStatus.ApprovalRequired ? "ActionApprovalRequired" : "ActionDenied",
            status, $"{errorCode}: {errorMessage}", cancellationToken,
            approvalRequestId: approvalRequestId).ConfigureAwait(false);
        return new ActionExecutionResult
        {
            Status = status,
            ActionName = request.ActionName,
            CorrelationId = request.CorrelationId,
            ErrorCode = errorCode,
            ErrorMessage = errorMessage,
            ApprovalRequestId = approvalRequestId,
            AuditRecorded = auditRecorded
        };
    }

    private async ValueTask<bool> TryWriteOutcomeAsync(
        ActionExecutionRequest request, string? actorId, string eventName,
        ActionExecutionStatus status, string detail, CancellationToken cancellationToken,
        ActionExecutionIdentity? identity = null,
        ActionGovernanceDescriptor? descriptor = null,
        string? approvalRequestId = null)
    {
        try
        {
            await _auditSink.WriteAsync(
                CreateAudit(request, actorId, eventName, status, detail, identity, descriptor, approvalRequestId),
                cancellationToken).ConfigureAwait(false);
            return true;
        }
        catch (OperationCanceledException) { throw; }
        catch { return false; }
    }

    private ActionExecutionAuditRecord CreateAudit(
        ActionExecutionRequest request, string? actorId, string eventName,
        ActionExecutionStatus status, string detail,
        ActionExecutionIdentity? identity = null,
        ActionGovernanceDescriptor? descriptor = null,
        string? approvalRequestId = null) =>
        new()
        {
            ActionName = request.ActionName,
            CorrelationId = request.CorrelationId,
            EventName = eventName,
            OccurredAt = _timeProvider.GetUtcNow(),
            ActorId = actorId,
            AgentId = identity?.AgentId,
            AuthorityTokenId = identity?.Authority.TokenId,
            RuntimeProfileName = identity?.RuntimeProfile.Name,
            CapabilityId = descriptor?.CapabilityId,
            ApprovalEvidencePresent = identity?.ApprovalEvidence is not null,
            ApprovalRequestId = approvalRequestId ?? identity?.ApprovalEvidence?.RequestId,
            ApprovalDecisionId = identity?.ApprovalEvidence?.DecisionId,
            Status = status,
            Detail = detail
        };

    private static ActionExecutionResult Invalid(ActionExecutionRequest request, string message) =>
        new()
        {
            Status = ActionExecutionStatus.InvalidRequest,
            ActionName = request.ActionName,
            CorrelationId = request.CorrelationId,
            ErrorCode = "ACTION_REQUEST_INVALID",
            ErrorMessage = message
        };

    private static bool IsValid(ActionGovernanceDescriptor descriptor, string actionName) =>
        string.Equals(descriptor.ActionId, actionName, StringComparison.OrdinalIgnoreCase)
        && !string.IsNullOrWhiteSpace(descriptor.CapabilityId)
        && !string.IsNullOrWhiteSpace(descriptor.OriginComponent)
        && !string.IsNullOrWhiteSpace(descriptor.TargetComponent)
        && !string.IsNullOrWhiteSpace(descriptor.OriginLayer)
        && !string.IsNullOrWhiteSpace(descriptor.TargetLayer)
        && !string.IsNullOrWhiteSpace(descriptor.RiskClassification)
        && !string.Equals(descriptor.RiskClassification, "Unclassified", StringComparison.OrdinalIgnoreCase)
        && descriptor.ResponsibilityDomains is { Count: > 0 }
        && descriptor.ResponsibilityDomains.All(domain => !string.IsNullOrWhiteSpace(domain));
}