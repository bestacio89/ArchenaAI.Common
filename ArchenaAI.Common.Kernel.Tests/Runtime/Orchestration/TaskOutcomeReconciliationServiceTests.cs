using ArchenaAI.Common.Semantic.Runtime.State;
using FluentAssertions;
using Moq;

namespace ArchenaAI.Common.Kernel.Tests.Runtime.Orchestration;

public sealed class TaskOutcomeReconciliationServiceTests
{
    [Theory]
    [InlineData(TaskReconciliationOutcome.SafeToRetry, TaskExecutionStatus.Ready)]
    [InlineData(TaskReconciliationOutcome.ExecutionCompleted, TaskExecutionStatus.AwaitingQa)]
    [InlineData(TaskReconciliationOutcome.ExecutionFailed, TaskExecutionStatus.Failed)]
    public async Task ReconcileAsync_ShouldValidateAndApplyDedicatedEvidenceBackedTransition(
        TaskReconciliationOutcome outcome,
        TaskExecutionStatus expectedStatus)
    {
        var now = DateTimeOffset.Parse("2026-12-22T10:00:00Z");
        var previousEvidence = Evidence(TaskReconciliationOutcome.ExecutionFailed) with
        {
            ReconciliationId = "reconciliation-prior",
            ReconciledAt = DateTimeOffset.Parse("2026-12-22T09:30:00Z")
        };
        var snapshot = Snapshot() with { ReconciliationHistory = [previousEvidence] };
        var evidence = Evidence(outcome);
        var reconciled = snapshot with
        {
            Version = 12,
            Status = expectedStatus,
            ReconciliationHistory = [.. snapshot.ReconciliationHistory, evidence],
            FailureCode = outcome == TaskReconciliationOutcome.ExecutionFailed ? "RECONCILED_EXECUTION_FAILURE" : null
        };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        store.Setup(x => x.TryReconcileOutcomeAsync(
                "task-1", 11, evidence, now, It.IsAny<CancellationToken>()))
            .ReturnsAsync(reconciled);
        var validator = new Mock<ITaskOutcomeReconciliationValidator>(MockBehavior.Strict);
        validator.Setup(x => x.ValidateAsync(evidence, It.IsAny<CancellationToken>())).ReturnsAsync(true);
        var service = new TaskOutcomeReconciliationService(store.Object, validator.Object, new FixedTimeProvider(now));

        var result = await service.ReconcileAsync("task-1", 11, evidence, CancellationToken.None);

        result.Should().Be(reconciled);
        result!.Status.Should().Be(expectedStatus);
        result.ReconciliationHistory.Should().HaveCount(2);
        result.ReconciliationHistory.Should().Contain(previousEvidence);
        result.ReconciliationHistory.Should().Contain(evidence);
        validator.VerifyAll();
        store.VerifyAll();
    }

    [Fact]
    public async Task ReconcileAsync_ShouldNotWriteWhenHostRejectsEvidence()
    {
        var snapshot = Snapshot();
        var evidence = Evidence(TaskReconciliationOutcome.SafeToRetry);
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        var validator = new Mock<ITaskOutcomeReconciliationValidator>(MockBehavior.Strict);
        validator.Setup(x => x.ValidateAsync(evidence, It.IsAny<CancellationToken>())).ReturnsAsync(false);
        var service = new TaskOutcomeReconciliationService(store.Object, validator.Object, TimeProvider.System);

        var act = () => service.ReconcileAsync("task-1", 11, evidence, CancellationToken.None).AsTask();

        await act.Should().ThrowAsync<UnauthorizedAccessException>();
        validator.VerifyAll();
        store.Verify(x => x.TryReconcileOutcomeAsync(It.IsAny<string>(), It.IsAny<long>(),
            It.IsAny<TaskOutcomeReconciliationEvidence>(), It.IsAny<DateTimeOffset>(),
            It.IsAny<CancellationToken>()), Times.Never);
        store.VerifyAll();
    }

    [Fact]
    public async Task ReconcileAsync_ShouldRejectStaleVersionOrWrongLifecycleWithoutValidationOrWrite()
    {
        var snapshot = Snapshot() with { Version = 12 };
        var evidence = Evidence(TaskReconciliationOutcome.SafeToRetry);
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        var validator = new Mock<ITaskOutcomeReconciliationValidator>(MockBehavior.Strict);
        var service = new TaskOutcomeReconciliationService(store.Object, validator.Object, TimeProvider.System);

        var result = await service.ReconcileAsync("task-1", 11, evidence, CancellationToken.None);

        result.Should().BeNull();
        validator.VerifyNoOtherCalls();
        store.VerifyAll();
    }

    [Fact]
    public async Task ReconcileAsync_ShouldRejectTaskOutsideReconciliationRequiredState()
    {
        var snapshot = Snapshot() with { Status = TaskExecutionStatus.Ready };
        var evidence = Evidence(TaskReconciliationOutcome.SafeToRetry);
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        var validator = new Mock<ITaskOutcomeReconciliationValidator>(MockBehavior.Strict);
        var service = new TaskOutcomeReconciliationService(store.Object, validator.Object, TimeProvider.System);

        var result = await service.ReconcileAsync("task-1", 11, evidence, CancellationToken.None);

        result.Should().BeNull();
        validator.VerifyNoOtherCalls();
        store.VerifyAll();
    }

    [Fact]
    public async Task ReconcileAsync_ShouldRejectIncompleteOrMismatchedEvidenceBeforeValidation()
    {
        var snapshot = Snapshot();
        var evidence = Evidence(TaskReconciliationOutcome.SafeToRetry) with { TaskId = "another-task", EvidenceReference = "" };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(snapshot);
        var validator = new Mock<ITaskOutcomeReconciliationValidator>(MockBehavior.Strict);
        var service = new TaskOutcomeReconciliationService(store.Object, validator.Object, TimeProvider.System);

        var act = () => service.ReconcileAsync("task-1", 11, evidence, CancellationToken.None).AsTask();

        await act.Should().ThrowAsync<ArgumentException>();
        validator.VerifyNoOtherCalls();
        store.VerifyAll();
    }

    private static TaskOutcomeReconciliationEvidence Evidence(TaskReconciliationOutcome outcome) => new()
    {
        ReconciliationId = "reconciliation-1",
        TaskId = "task-1",
        ReconcilerId = "operator-1",
        Outcome = outcome,
        EvidenceReference = "evidence://incident/123",
        Reason = "The downstream system state was independently verified.",
        ReconciledAt = DateTimeOffset.Parse("2026-12-22T09:59:00Z")
    };

    private static TaskExecutionSnapshot Snapshot() => new()
    {
        TaskId = "task-1",
        ContractVersion = 1,
        CorrelationId = "correlation-1",
        Contract = TestTaskContract.Create("task-1"),
        Status = TaskExecutionStatus.ReconciliationRequired,
        Version = 11,
        CreatedAt = DateTimeOffset.Parse("2026-12-22T09:00:00Z"),
        UpdatedAt = DateTimeOffset.Parse("2026-12-22T09:30:00Z")
    };

    private sealed class FixedTimeProvider(DateTimeOffset now) : TimeProvider
    {
        public override DateTimeOffset GetUtcNow() => now;
    }
}
