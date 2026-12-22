using ArchenaAI.Common.Kernel.Tests.Runtime.Orchestration;
using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using ArchenaAI.Common.Semantic.Runtime.Execution;
using ArchenaAI.Common.Semantic.Runtime.Scheduling;
using ArchenaAI.Common.Semantic.Runtime.State;
using FluentAssertions;
using Moq;

namespace ArchenaAI.Common.Kernel.Tests.Runtime.Execution;

public sealed class ExecutionEngineTests
{
    [Fact]
    public async Task ExecuteAsync_ShouldTransitionToRunningAndAwaitingQaAndPreserveOutputReference()
    {
        var now = DateTimeOffset.Parse("2026-12-22T10:00:00Z");
        var contract = TestTaskContract.Create("task-1", assignedProfileId: "backend");
        var claimed = Snapshot(contract, TaskExecutionStatus.Claimed, 4, "lease-1");
        var running = claimed with { Status = TaskExecutionStatus.Running, Version = 5 };
        var awaitingQa = running with
        {
            Status = TaskExecutionStatus.AwaitingQa,
            Version = 6,
            OutputReference = "artifact://build/123"
        };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(claimed);
        store.Setup(x => x.TryTransitionAsync(
                It.Is<TaskExecutionTransition>(t => t.TargetStatus == TaskExecutionStatus.Running && t.ExpectedVersion == 4),
                It.IsAny<CancellationToken>()))
            .ReturnsAsync(running);
        store.Setup(x => x.TryTransitionAsync(
                It.Is<TaskExecutionTransition>(t => t.TargetStatus == TaskExecutionStatus.AwaitingQa &&
                    t.ExpectedVersion == 5 && t.OutputReference == "artifact://build/123"),
                It.IsAny<CancellationToken>()))
            .ReturnsAsync(awaitingQa);

        var profiles = new AgentProfileRegistry();
        profiles.Register(TestAgentProfile.Create("backend", AgentRole.BackendDeveloper));
        var executor = new Mock<ITaskAgentExecutor>(MockBehavior.Strict);
        executor.Setup(x => x.ExecuteAsync(contract, It.IsAny<AgentProfile>(), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new TaskAgentExecutionResult
            {
                Succeeded = true,
                SideEffectsMayHaveOccurred = true,
                OutputReference = "artifact://build/123"
            });

        var engine = new ExecutionEngine(store.Object, profiles, executor.Object,
            new TaskExecutionOptions { ExecutionTimeout = TimeSpan.FromMinutes(1) },
            new FixedTimeProvider(now));

        var result = await engine.ExecuteAsync(
            new TaskExecutionLease("task-1", "lease-1", "worker-1", 4, now.AddMinutes(5)),
            CancellationToken.None);

        result.Should().Be(awaitingQa);
        executor.Verify(x => x.ExecuteAsync(contract, It.Is<AgentProfile>(p => p.Id == "backend"),
            It.IsAny<CancellationToken>()), Times.Once);
        store.VerifyAll();
        executor.VerifyAll();
    }

    [Fact]
    public async Task ExecuteAsync_ShouldNotInvokeExecutorWhenLeaseSnapshotIsStale()
    {
        var contract = TestTaskContract.Create("task-1", assignedProfileId: "backend");
        var claimed = Snapshot(contract, TaskExecutionStatus.Claimed, 9, "lease-current");
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(claimed);
        var executor = new Mock<ITaskAgentExecutor>(MockBehavior.Strict);
        var profiles = new AgentProfileRegistry();
        profiles.Register(TestAgentProfile.Create("backend", AgentRole.BackendDeveloper));

        var engine = new ExecutionEngine(store.Object, profiles, executor.Object,
            new TaskExecutionOptions(), TimeProvider.System);

        var result = await engine.ExecuteAsync(
            new TaskExecutionLease("task-1", "lease-stale", "worker-1", 8, DateTimeOffset.UtcNow),
            CancellationToken.None);

        result.Should().BeNull();
        executor.VerifyNoOtherCalls();
        store.VerifyAll();
    }

    [Fact]
    public async Task ExecuteAsync_ShouldFailClosedOnProfileRoleMismatchBeforeCallingExecutor()
    {
        var now = DateTimeOffset.UtcNow;
        var contract = TestTaskContract.Create("task-1", assignedProfileId: "qa");
        var claimed = Snapshot(contract, TaskExecutionStatus.Claimed, 1, "lease-1");
        var running = claimed with { Status = TaskExecutionStatus.Running, Version = 2 };
        var failed = running with
        {
            Status = TaskExecutionStatus.Failed,
            Version = 3,
            FailureCode = "PROFILE_ROLE_MISMATCH"
        };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(claimed);
        store.Setup(x => x.TryTransitionAsync(
                It.Is<TaskExecutionTransition>(t => t.TargetStatus == TaskExecutionStatus.Running),
                It.IsAny<CancellationToken>()))
            .ReturnsAsync(running);
        store.Setup(x => x.TryTransitionAsync(
                It.Is<TaskExecutionTransition>(t => t.TargetStatus == TaskExecutionStatus.Failed &&
                    t.FailureCode == "PROFILE_ROLE_MISMATCH"),
                It.IsAny<CancellationToken>()))
            .ReturnsAsync(failed);

        var profiles = new AgentProfileRegistry();
        profiles.Register(TestAgentProfile.Create("qa", AgentRole.QaLead));
        var executor = new Mock<ITaskAgentExecutor>(MockBehavior.Strict);
        var engine = new ExecutionEngine(store.Object, profiles, executor.Object,
            new TaskExecutionOptions(), TimeProvider.System);

        var result = await engine.ExecuteAsync(
            new TaskExecutionLease("task-1", "lease-1", "worker-1", 1, now.AddMinutes(5)),
            CancellationToken.None);

        result!.FailureCode.Should().Be("PROFILE_ROLE_MISMATCH");
        executor.VerifyNoOtherCalls();
        store.VerifyAll();
    }

    [Fact]
    public async Task ExecuteAsync_ShouldMarkOutcomeUnknownWhenExecutorThrowsAfterInvocation()
    {
        var now = DateTimeOffset.UtcNow;
        var contract = TestTaskContract.Create("task-1", assignedProfileId: "backend");
        var claimed = Snapshot(contract, TaskExecutionStatus.Claimed, 1, "lease-1");
        var running = claimed with { Status = TaskExecutionStatus.Running, Version = 2 };
        var unknown = running with
        {
            Status = TaskExecutionStatus.OutcomeUnknown,
            Version = 3,
            FailureCode = "EXECUTOR_EXCEPTION"
        };
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        store.Setup(x => x.GetAsync("task-1", It.IsAny<CancellationToken>())).ReturnsAsync(claimed);
        store.Setup(x => x.TryTransitionAsync(
                It.Is<TaskExecutionTransition>(t => t.TargetStatus == TaskExecutionStatus.Running),
                It.IsAny<CancellationToken>()))
            .ReturnsAsync(running);
        store.Setup(x => x.TryTransitionAsync(
                It.Is<TaskExecutionTransition>(t => t.TargetStatus == TaskExecutionStatus.OutcomeUnknown &&
                    t.FailureCode == "EXECUTOR_EXCEPTION"),
                It.IsAny<CancellationToken>()))
            .ReturnsAsync(unknown);

        var profiles = new AgentProfileRegistry();
        profiles.Register(TestAgentProfile.Create("backend", AgentRole.BackendDeveloper));
        var executor = new Mock<ITaskAgentExecutor>(MockBehavior.Strict);
        executor.Setup(x => x.ExecuteAsync(contract, It.IsAny<AgentProfile>(), It.IsAny<CancellationToken>()))
            .Returns(() => ValueTask.FromException<TaskAgentExecutionResult>(
                new IOException("The downstream acknowledgement was lost.")));

        var engine = new ExecutionEngine(store.Object, profiles, executor.Object,
            new TaskExecutionOptions(), new FixedTimeProvider(now));

        var result = await engine.ExecuteAsync(
            new TaskExecutionLease("task-1", "lease-1", "worker-1", 1, now.AddMinutes(5)),
            CancellationToken.None);

        result.Should().Be(unknown);
        result!.Status.Should().Be(TaskExecutionStatus.OutcomeUnknown);
        executor.VerifyAll();
        store.VerifyAll();
    }

    private static TaskExecutionSnapshot Snapshot(
        ArchenaAI.Common.Semantic.Kernel.Tasks.StructuredTaskContract contract,
        TaskExecutionStatus status,
        long version,
        string leaseId) => new()
    {
        TaskId = contract.Id,
        ContractVersion = contract.Version,
        CorrelationId = contract.CorrelationId,
        Contract = contract,
        Status = status,
        Version = version,
        CreatedAt = DateTimeOffset.UtcNow,
        UpdatedAt = DateTimeOffset.UtcNow,
        LeaseId = leaseId,
        LeaseOwner = "worker-1",
        LeaseExpiresAt = DateTimeOffset.UtcNow.AddMinutes(5)
    };

    private sealed class FixedTimeProvider(DateTimeOffset now) : TimeProvider
    {
        public override DateTimeOffset GetUtcNow() => now;
    }
}
