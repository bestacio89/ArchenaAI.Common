using ArchenaAI.Common.Kernel.Tests.Runtime.Orchestration;
using ArchenaAI.Common.Semantic.Runtime.Scheduling;
using ArchenaAI.Common.Semantic.Runtime.State;
using FluentAssertions;
using Moq;

namespace ArchenaAI.Common.Kernel.Tests.Runtime.Scheduling;

public sealed class RuntimeSchedulerTests
{
    [Fact]
    public async Task ClaimBatchAsync_ShouldClaimInStableOrderAndRespectConcurrencyBound()
    {
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        var now = DateTimeOffset.Parse("2026-12-22T10:00:00Z");
        var candidates = new[]
        {
            Snapshot("task-c", now.AddMinutes(2)),
            Snapshot("task-b", now),
            Snapshot("task-a", now)
        };

        store.Setup(x => x.GetSchedulableAsync(10, It.IsAny<CancellationToken>()))
            .ReturnsAsync(candidates);

        var claimed = new List<string>();
        store.Setup(x => x.TryClaimAsync(It.IsAny<string>(), "worker-1", now, TimeSpan.FromMinutes(5), It.IsAny<CancellationToken>()))
            .Callback<string, string, DateTimeOffset, TimeSpan, CancellationToken>((taskId, _, _, _, _) => claimed.Add(taskId))
            .Returns((string taskId, string owner, DateTimeOffset issuedAt, TimeSpan duration, CancellationToken _) =>
                ValueTask.FromResult<TaskExecutionLease?>(new TaskExecutionLease(taskId, $"lease-{taskId}", owner, 1, issuedAt.Add(duration))));

        var scheduler = new RuntimeScheduler(
            store.Object,
            new TaskExecutionOptions
            {
                MaxConcurrentExecutions = 2,
                SchedulingBatchSize = 10,
                ExecutionLeaseDuration = TimeSpan.FromMinutes(5)
            },
            new FixedTimeProvider(now));

        var leases = await scheduler.ClaimBatchAsync("worker-1", CancellationToken.None);

        claimed.Should().Equal("task-b", "task-a");
        leases.Select(x => x.TaskId).Should().Equal("task-b", "task-a");
        store.Verify(x => x.TryClaimAsync("task-c", It.IsAny<string>(), It.IsAny<DateTimeOffset>(),
            It.IsAny<TimeSpan>(), It.IsAny<CancellationToken>()), Times.Never);
        store.VerifyAll();
    }

    [Fact]
    public async Task ClaimBatchAsync_ShouldContinueWhenAnotherRuntimeWinsAClaim()
    {
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        var now = DateTimeOffset.UtcNow;
        store.Setup(x => x.GetSchedulableAsync(3, It.IsAny<CancellationToken>()))
            .ReturnsAsync(new[] { Snapshot("task-a", now), Snapshot("task-b", now.AddSeconds(1)) });
        store.Setup(x => x.TryClaimAsync("task-a", "worker-2", now, TimeSpan.FromMinutes(5), It.IsAny<CancellationToken>()))
            .ReturnsAsync((TaskExecutionLease?)null);
        store.Setup(x => x.TryClaimAsync("task-b", "worker-2", now, TimeSpan.FromMinutes(5), It.IsAny<CancellationToken>()))
            .ReturnsAsync(new TaskExecutionLease("task-b", "lease-b", "worker-2", 2, now.AddMinutes(5)));

        var scheduler = new RuntimeScheduler(store.Object,
            new TaskExecutionOptions { MaxConcurrentExecutions = 2, SchedulingBatchSize = 3 },
            new FixedTimeProvider(now));

        var leases = await scheduler.ClaimBatchAsync("worker-2", CancellationToken.None);

        leases.Should().ContainSingle().Which.TaskId.Should().Be("task-b");
        store.VerifyAll();
    }

    [Fact]
    public async Task ClaimBatchAsync_ShouldRejectInvalidBoundsBeforeReadingStore()
    {
        var store = new Mock<ITaskExecutionStore>(MockBehavior.Strict);
        var scheduler = new RuntimeScheduler(store.Object,
            new TaskExecutionOptions { MaxConcurrentExecutions = 0 },
            TimeProvider.System);

        var act = () => scheduler.ClaimBatchAsync("worker-1", CancellationToken.None).AsTask();

        await act.Should().ThrowAsync<InvalidOperationException>()
            .WithMessage("*MaxConcurrentExecutions*");
        store.VerifyNoOtherCalls();
    }

    private static TaskExecutionSnapshot Snapshot(string taskId, DateTimeOffset createdAt) => new()
    {
        TaskId = taskId,
        ContractVersion = 1,
        CorrelationId = $"correlation-{taskId}",
        Contract = TestTaskContract.Create(taskId),
        Status = TaskExecutionStatus.Ready,
        Version = 1,
        CreatedAt = createdAt,
        UpdatedAt = createdAt
    };

    private sealed class FixedTimeProvider(DateTimeOffset now) : TimeProvider
    {
        public override DateTimeOffset GetUtcNow() => now;
    }
}
