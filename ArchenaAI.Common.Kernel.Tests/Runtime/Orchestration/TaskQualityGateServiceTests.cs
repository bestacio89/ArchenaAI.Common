using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using ArchenaAI.Common.Semantic.Kernel.Tasks;
using ArchenaAI.Common.Semantic.Runtime.State;
using FluentAssertions;
using Moq;

namespace ArchenaAI.Common.Kernel.Tests.Runtime.Orchestration;

public sealed class TaskQualityGateServiceTests
{
    [Fact]
    public async Task RecordEvidenceAsync_ShouldPersistAcceptedEvidenceWithoutCompletingUntilAllGatesExist()
    {
        var contract = TestTaskContract.Create("task-1");
        var snapshot = Snapshot(contract, TaskExecutionStatus.AwaitingQa, 7);
        var evidence = Evidence("task-1", TaskQualityGate.RequirementsAnalysis);
        var updated = snapshot with { Version = 8, QaEvidence = [evidence], QaEvidenceHistory = [evidence] };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        store.Setup(x => x.TryRecordQaEvidenceAsync("task-1", 7, evidence, It.IsAny<CancellationToken>()))
            .ReturnsAsync(updated);

        var profiles = new AgentProfileRegistry();
        profiles.Register(TestAgentProfile.Create("qa-lead", AgentRole.QaLead));
        var validator = new Mock<ITaskAuthorityDecisionValidator>(MockBehavior.Strict);
        var service = new TaskQualityGateService(store.Object, profiles, validator.Object, TimeProvider.System);

        var result = await service.RecordEvidenceAsync("task-1", 7, evidence, CancellationToken.None);

        result.Should().Be(updated);
        result!.Status.Should().Be(TaskExecutionStatus.AwaitingQa);
        store.Verify(x => x.TryCompleteQaAsync(It.IsAny<string>(), It.IsAny<long>(),
            It.IsAny<DateTimeOffset>(), It.IsAny<CancellationToken>()), Times.Never);
        store.VerifyAll();
        validator.VerifyNoOtherCalls();
    }

    [Fact]
    public async Task RecordEvidenceAsync_ShouldMoveToAwaitingAuthorityOnlyAfterEveryMandatoryGateIsAccepted()
    {
        var contract = TestTaskContract.Create("task-1");
        var priorEvidence = Enum.GetValues<TaskQualityGate>()
            .Where(gate => gate != TaskQualityGate.FinalDisposition)
            .Select(gate => Evidence("task-1", gate))
            .ToArray();
        var snapshot = Snapshot(contract, TaskExecutionStatus.AwaitingQa, 20) with
        {
            QaEvidence = priorEvidence,
            QaEvidenceHistory = priorEvidence
        };
        var finalEvidence = Evidence("task-1", TaskQualityGate.FinalDisposition);
        var evidenceRecorded = snapshot with
        {
            Version = 21,
            QaEvidence = [.. priorEvidence, finalEvidence],
            QaEvidenceHistory = [.. priorEvidence, finalEvidence]
        };
        var awaitingAuthority = evidenceRecorded with { Version = 22, Status = TaskExecutionStatus.AwaitingAuthority };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        store.Setup(x => x.TryRecordQaEvidenceAsync("task-1", 20, finalEvidence, It.IsAny<CancellationToken>()))
            .ReturnsAsync(evidenceRecorded);
        store.Setup(x => x.TryCompleteQaAsync("task-1", 21, It.IsAny<DateTimeOffset>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(awaitingAuthority);

        var profiles = new AgentProfileRegistry();
        profiles.Register(TestAgentProfile.Create("qa-lead", AgentRole.QaLead));
        var validator = new Mock<ITaskAuthorityDecisionValidator>(MockBehavior.Strict);
        var service = new TaskQualityGateService(store.Object, profiles, validator.Object, TimeProvider.System);

        var result = await service.RecordEvidenceAsync("task-1", 20, finalEvidence, CancellationToken.None);

        result.Should().Be(awaitingAuthority);
        result!.Status.Should().Be(TaskExecutionStatus.AwaitingAuthority);
        store.VerifyAll();
        validator.VerifyNoOtherCalls();
    }

    [Fact]
    public async Task RecordEvidenceAsync_ShouldRejectEvidenceFromUnregisteredOrNonQaProfile()
    {
        var contract = TestTaskContract.Create("task-1");
        var snapshot = Snapshot(contract, TaskExecutionStatus.AwaitingQa, 1);
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        var profiles = new AgentProfileRegistry();
        profiles.Register(TestAgentProfile.Create("backend", AgentRole.BackendDeveloper));
        var validator = new Mock<ITaskAuthorityDecisionValidator>(MockBehavior.Strict);
        var service = new TaskQualityGateService(store.Object, profiles, validator.Object, TimeProvider.System);

        var act = () => service.RecordEvidenceAsync("task-1", 1,
            Evidence("task-1", TaskQualityGate.RiskAssessment, "backend"), CancellationToken.None).AsTask();

        await act.Should().ThrowAsync<InvalidOperationException>()
            .WithMessage("*registered QA Lead*");
        store.VerifyAll();
        validator.VerifyNoOtherCalls();
    }

    [Fact]
    public async Task RecordEvidenceAsync_ShouldPersistRejectedEvidenceAtomicallyWithReworkTransition()
    {
        var contract = TestTaskContract.Create("task-1");
        var priorAccepted = Evidence("task-1", TaskQualityGate.RequirementsAnalysis);
        var snapshot = Snapshot(contract, TaskExecutionStatus.AwaitingQa, 7) with
        {
            QaEvidence = [priorAccepted],
            QaEvidenceHistory = [priorAccepted]
        };
        var rejectedEvidence = Evidence("task-1", TaskQualityGate.RiskAssessment) with
        {
            Accepted = false,
            ArtifactReference = "artifact://qa/risk-assessment/rejected"
        };
        var rework = snapshot with
        {
            Version = 8,
            Status = TaskExecutionStatus.ReworkRequired,
            QaEvidence = [],
            QaEvidenceHistory = [priorAccepted],
            RejectedQaEvidence = [rejectedEvidence],
            FailureCode = "QA_REWORK_REQUIRED",
            FailureReason = "QA Lead rejected gate RiskAssessment."
        };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        store.Setup(x => x.TryRecordRejectedQaEvidenceAsync(
                "task-1", 7, rejectedEvidence, It.IsAny<DateTimeOffset>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(rework);
        var profiles = new AgentProfileRegistry();
        profiles.Register(TestAgentProfile.Create("qa-lead", AgentRole.QaLead));
        var validator = new Mock<ITaskAuthorityDecisionValidator>(MockBehavior.Strict);
        var service = new TaskQualityGateService(store.Object, profiles, validator.Object, TimeProvider.System);

        var result = await service.RecordEvidenceAsync("task-1", 7, rejectedEvidence, CancellationToken.None);

        result.Should().Be(rework);
        result!.Status.Should().Be(TaskExecutionStatus.ReworkRequired);
        result.QaEvidence.Should().BeEmpty();
        result.QaEvidenceHistory.Should().ContainSingle().Which.Should().Be(priorAccepted);
        result.RejectedQaEvidence.Should().ContainSingle().Which.Should().Be(rejectedEvidence);
        store.Verify(x => x.TryTransitionAsync(It.IsAny<TaskExecutionTransition>(), It.IsAny<CancellationToken>()), Times.Never);
        store.Verify(x => x.TryRecordQaEvidenceAsync(It.IsAny<string>(), It.IsAny<long>(),
            It.IsAny<TaskQualityGateEvidence>(), It.IsAny<CancellationToken>()), Times.Never);
        store.VerifyAll();
        validator.VerifyNoOtherCalls();
    }

    [Fact]
    public async Task RecordEvidenceAsync_ShouldAllowAcceptedEvidenceAfterPriorRejectedGateWasReworked()
    {
        var contract = TestTaskContract.Create("task-1");
        var rejectedEvidence = Evidence("task-1", TaskQualityGate.RiskAssessment) with { Accepted = false };
        var snapshot = Snapshot(contract, TaskExecutionStatus.AwaitingQa, 12) with
        {
            QaEvidence = [],
            RejectedQaEvidence = [rejectedEvidence]
        };
        var acceptedEvidence = Evidence("task-1", TaskQualityGate.RiskAssessment);
        var updated = snapshot with
        {
            Version = 13,
            QaEvidence = [acceptedEvidence],
            QaEvidenceHistory = [acceptedEvidence]
        };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        store.Setup(x => x.TryRecordQaEvidenceAsync("task-1", 12, acceptedEvidence, It.IsAny<CancellationToken>()))
            .ReturnsAsync(updated);
        var profiles = new AgentProfileRegistry();
        profiles.Register(TestAgentProfile.Create("qa-lead", AgentRole.QaLead));
        var validator = new Mock<ITaskAuthorityDecisionValidator>(MockBehavior.Strict);
        var service = new TaskQualityGateService(store.Object, profiles, validator.Object, TimeProvider.System);

        var result = await service.RecordEvidenceAsync("task-1", 12, acceptedEvidence, CancellationToken.None);

        result.Should().Be(updated);
        result!.QaEvidence.Should().ContainSingle().Which.Should().Be(acceptedEvidence);
        result.RejectedQaEvidence.Should().ContainSingle().Which.Should().Be(rejectedEvidence);
        store.VerifyAll();
        validator.VerifyNoOtherCalls();
    }

    [Fact]
    public async Task ApplyHumanDispositionAsync_ShouldRequireTrustedQaAuthorityValidationBeforePersistence()
    {
        var contract = TestTaskContract.Create("task-1");
        var evidence = Enum.GetValues<TaskQualityGate>()
            .Select(gate => Evidence("task-1", gate))
            .ToArray();
        var snapshot = Snapshot(contract, TaskExecutionStatus.AwaitingAuthority, 30) with
        {
            QaEvidence = evidence,
            QaEvidenceHistory = evidence
        };
        var decision = new TaskAuthorityDecisionEvidence
        {
            DecisionId = "decision-1",
            TaskId = "task-1",
            HumanActorId = "human-qa-1",
            AuthorityId = "authority-qa",
            AuthorityRole = HumanAuthorityRole.QaAuthority,
            Approved = true,
            Reason = "All mandatory quality gates passed.",
            DecidedAt = DateTimeOffset.UtcNow
        };
        var completed = snapshot with
        {
            Version = 31,
            Status = TaskExecutionStatus.Completed,
            HumanQaDisposition = decision
        };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        var validator = new Mock<ITaskAuthorityDecisionValidator>(MockBehavior.Strict);
        validator.Setup(x => x.ValidateQaAuthorityAsync(decision, It.IsAny<CancellationToken>()))
            .ReturnsAsync(true);
        store.Setup(x => x.TryApplyHumanDispositionAsync("task-1", 30, decision, It.IsAny<CancellationToken>()))
            .ReturnsAsync(completed);

        var service = new TaskQualityGateService(store.Object, new AgentProfileRegistry(), validator.Object, TimeProvider.System);

        var result = await service.ApplyHumanDispositionAsync("task-1", 30, decision, CancellationToken.None);

        result.Should().Be(completed);
        result!.Status.Should().Be(TaskExecutionStatus.Completed);
        validator.VerifyAll();
        store.VerifyAll();
    }

    [Fact]
    public async Task ApplyHumanDispositionAsync_ShouldClearActiveQaEvidenceWhenHumanAuthorityRejectsDisposition()
    {
        var contract = TestTaskContract.Create("task-1");
        var acceptedEvidence = Enum.GetValues<TaskQualityGate>()
            .Select(gate => Evidence("task-1", gate))
            .ToArray();
        var snapshot = Snapshot(contract, TaskExecutionStatus.AwaitingAuthority, 30) with
        {
            QaEvidence = acceptedEvidence,
            QaEvidenceHistory = acceptedEvidence
        };
        var decision = new TaskAuthorityDecisionEvidence
        {
            DecisionId = "decision-rework",
            TaskId = "task-1",
            HumanActorId = "human-qa-1",
            AuthorityId = "authority-qa",
            AuthorityRole = HumanAuthorityRole.QaAuthority,
            Approved = false,
            Reason = "The implementation requires further work.",
            DecidedAt = DateTimeOffset.UtcNow
        };
        var rework = snapshot with
        {
            Version = 31,
            Status = TaskExecutionStatus.ReworkRequired,
            QaEvidence = [],
            HumanQaDisposition = decision
        };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        var validator = new Mock<ITaskAuthorityDecisionValidator>(MockBehavior.Strict);
        validator.Setup(x => x.ValidateQaAuthorityAsync(decision, It.IsAny<CancellationToken>()))
            .ReturnsAsync(true);
        store.Setup(x => x.TryApplyHumanDispositionAsync("task-1", 30, decision, It.IsAny<CancellationToken>()))
            .ReturnsAsync(rework);
        var service = new TaskQualityGateService(store.Object, new AgentProfileRegistry(), validator.Object, TimeProvider.System);

        var result = await service.ApplyHumanDispositionAsync("task-1", 30, decision, CancellationToken.None);

        result.Should().Be(rework);
        result!.Status.Should().Be(TaskExecutionStatus.ReworkRequired);
        result.QaEvidence.Should().BeEmpty();
        result.QaEvidenceHistory.Should().BeEquivalentTo(acceptedEvidence);
        validator.VerifyAll();
        store.VerifyAll();
    }

    [Fact]
    public async Task ApplyHumanDispositionAsync_ShouldNotPersistWhenHostRejectsAuthority()
    {
        var contract = TestTaskContract.Create("task-1");
        var evidence = Enum.GetValues<TaskQualityGate>().Select(gate => Evidence("task-1", gate)).ToArray();
        var snapshot = Snapshot(contract, TaskExecutionStatus.AwaitingAuthority, 30) with { QaEvidence = evidence };
        var decision = new TaskAuthorityDecisionEvidence
        {
            DecisionId = "decision-2",
            TaskId = "task-1",
            HumanActorId = "untrusted-human",
            AuthorityId = "unknown-authority",
            AuthorityRole = HumanAuthorityRole.QaAuthority,
            Approved = true,
            Reason = "Attempted approval.",
            DecidedAt = DateTimeOffset.UtcNow
        };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        var validator = new Mock<ITaskAuthorityDecisionValidator>(MockBehavior.Strict);
        validator.Setup(x => x.ValidateQaAuthorityAsync(decision, It.IsAny<CancellationToken>()))
            .ReturnsAsync(false);

        var service = new TaskQualityGateService(store.Object, new AgentProfileRegistry(), validator.Object, TimeProvider.System);

        var act = () => service.ApplyHumanDispositionAsync("task-1", 30, decision, CancellationToken.None).AsTask();

        await act.Should().ThrowAsync<UnauthorizedAccessException>()
            .WithMessage("*did not validate*");
        validator.VerifyAll();
        store.Verify(x => x.TryApplyHumanDispositionAsync(It.IsAny<string>(), It.IsAny<long>(),
            It.IsAny<TaskAuthorityDecisionEvidence>(), It.IsAny<CancellationToken>()), Times.Never);
        store.VerifyAll();
    }

    private static TaskQualityGateEvidence Evidence(
        string taskId,
        TaskQualityGate gate,
        string profileId = "qa-lead") => new()
    {
        EvidenceId = $"evidence-{gate}",
        TaskId = taskId,
        Gate = gate,
        QaAgentProfileId = profileId,
        Accepted = true,
        ArtifactReference = $"artifact://qa/{gate}",
        RecordedAt = DateTimeOffset.UtcNow
    };

    private static TaskExecutionSnapshot Snapshot(
        ArchenaAI.Common.Semantic.Kernel.Tasks.StructuredTaskContract contract,
        TaskExecutionStatus status,
        long version) => new()
    {
        TaskId = contract.Id,
        ContractVersion = contract.Version,
        CorrelationId = contract.CorrelationId,
        Contract = contract,
        Status = status,
        Version = version,
        CreatedAt = DateTimeOffset.UtcNow,
        UpdatedAt = DateTimeOffset.UtcNow
    };
}
