using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using ArchenaAI.Common.Semantic.Kernel.Tasks;

namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Enforces QA Lead evidence at every mandatory gate and a separate human QA Authority disposition.</summary>
public sealed class TaskQualityGateService(
    ITaskExecutionStore store,
    AgentProfileRegistry profiles,
    ITaskAuthorityDecisionValidator authorityValidator,
    TimeProvider timeProvider)
{
    public async ValueTask<TaskExecutionSnapshot?> RecordEvidenceAsync(
        string taskId,
        long expectedVersion,
        TaskQualityGateEvidence evidence,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(evidence);
        var snapshot = await store.GetAsync(taskId, cancellationToken).ConfigureAwait(false);
        if (snapshot is null || snapshot.Version != expectedVersion || snapshot.Status != TaskExecutionStatus.AwaitingQa)
            return null;
        if (!Enum.IsDefined(evidence.Gate) || !snapshot.Contract.QualityRequirements.Any(x => x.Gate == evidence.Gate && x.IsMandatory))
            throw new InvalidOperationException("The evidence does not correspond to a mandatory task QA gate.");
        if (!profiles.TryGet(evidence.QaAgentProfileId, out var profile) || profile?.Role != AgentRole.QaLead)
            throw new InvalidOperationException("QA evidence must be produced by a registered QA Lead specialist profile.");
        if (!string.Equals(evidence.TaskId, taskId, StringComparison.Ordinal) ||
            string.IsNullOrWhiteSpace(evidence.EvidenceId) || string.IsNullOrWhiteSpace(evidence.ArtifactReference))
            throw new ArgumentException("QA evidence is incomplete or bound to another task.", nameof(evidence));
        if (snapshot.QaEvidence.Any(x => x.Gate == evidence.Gate))
            throw new InvalidOperationException("A mandatory QA gate already has recorded evidence.");
        if (!evidence.Accepted)
        {
            var rework = await store.TryTransitionAsync(new TaskExecutionTransition(taskId, expectedVersion,
                TaskExecutionStatus.ReworkRequired, timeProvider.GetUtcNow(), FailureCode: "QA_REWORK_REQUIRED",
                FailureReason: $"QA Lead rejected gate {evidence.Gate}."), cancellationToken).ConfigureAwait(false);
            return rework;
        }
        var updated = await store.TryRecordQaEvidenceAsync(taskId, expectedVersion, evidence, cancellationToken).ConfigureAwait(false);
        if (updated is null) return null;
        var requiredGates = snapshot.Contract.QualityRequirements.Select(x => x.Gate).ToHashSet();
        if (requiredGates.SetEquals(updated.QaEvidence.Select(x => x.Gate)))
            return await store.TryTransitionAsync(new TaskExecutionTransition(taskId, updated.Version,
                TaskExecutionStatus.AwaitingAuthority, timeProvider.GetUtcNow()), cancellationToken).ConfigureAwait(false);
        return updated;
    }

    public async ValueTask<TaskExecutionSnapshot?> ApplyHumanDispositionAsync(
        string taskId,
        long expectedVersion,
        TaskAuthorityDecisionEvidence decision,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(decision);
        var snapshot = await store.GetAsync(taskId, cancellationToken).ConfigureAwait(false);
        if (snapshot is null || snapshot.Version != expectedVersion || snapshot.Status != TaskExecutionStatus.AwaitingAuthority)
            return null;
        if (!snapshot.Contract.QualityRequirements.Select(x => x.Gate).ToHashSet()
            .SetEquals(snapshot.QaEvidence.Select(x => x.Gate)))
            throw new InvalidOperationException("Human QA disposition is blocked until every mandatory QA gate has accepted evidence.");
        if (!string.Equals(decision.TaskId, taskId, StringComparison.Ordinal) ||
            decision.AuthorityRole != HumanAuthorityRole.QaAuthority ||
            string.IsNullOrWhiteSpace(decision.HumanActorId) ||
            string.IsNullOrWhiteSpace(decision.AuthorityId) ||
            string.IsNullOrWhiteSpace(decision.Reason))
            throw new ArgumentException("A task disposition requires an attributable human QA Authority decision.", nameof(decision));
        if (!await authorityValidator.ValidateQaAuthorityAsync(decision, cancellationToken).ConfigureAwait(false))
            throw new UnauthorizedAccessException("The host did not validate the human QA Authority decision.");
        return await store.TryApplyHumanDispositionAsync(taskId, expectedVersion, decision, cancellationToken).ConfigureAwait(false);
    }
}
