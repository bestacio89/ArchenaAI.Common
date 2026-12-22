using ArchenaAI.Common.Semantic.Runtime.State;
using FluentAssertions;

namespace ArchenaAI.Common.Kernel.Tests.Runtime.Orchestration;

public sealed class TaskExecutionStateMachineTests
{
    [Theory]
    [InlineData(TaskExecutionStatus.Submitted, TaskExecutionStatus.Ready)]
    [InlineData(TaskExecutionStatus.Ready, TaskExecutionStatus.Claimed)]
    [InlineData(TaskExecutionStatus.Claimed, TaskExecutionStatus.Running)]
    [InlineData(TaskExecutionStatus.Running, TaskExecutionStatus.AwaitingQa)]
    [InlineData(TaskExecutionStatus.AwaitingQa, TaskExecutionStatus.AwaitingAuthority)]
    [InlineData(TaskExecutionStatus.AwaitingAuthority, TaskExecutionStatus.Completed)]
    [InlineData(TaskExecutionStatus.Running, TaskExecutionStatus.OutcomeUnknown)]
    [InlineData(TaskExecutionStatus.OutcomeUnknown, TaskExecutionStatus.ReconciliationRequired)]
    public void CanTransition_ShouldAcceptDefinedLifecycleEdges(TaskExecutionStatus current, TaskExecutionStatus target)
    {
        TaskExecutionStateMachine.CanTransition(current, target).Should().BeTrue();
    }

    [Theory]
    [InlineData(TaskExecutionStatus.Completed, TaskExecutionStatus.Ready)]
    [InlineData(TaskExecutionStatus.Cancelled, TaskExecutionStatus.Running)]
    [InlineData(TaskExecutionStatus.Failed, TaskExecutionStatus.Claimed)]
    [InlineData(TaskExecutionStatus.OutcomeUnknown, TaskExecutionStatus.Ready)]
    [InlineData(TaskExecutionStatus.Running, TaskExecutionStatus.Completed)]
    public void CanTransition_ShouldRejectIllegalOrUnsafeEdges(TaskExecutionStatus current, TaskExecutionStatus target)
    {
        TaskExecutionStateMachine.CanTransition(current, target).Should().BeFalse();
    }

    [Theory]
    [InlineData(TaskExecutionStatus.Ready)]
    [InlineData(TaskExecutionStatus.Completed)]
    [InlineData(TaskExecutionStatus.Failed)]
    [InlineData(TaskExecutionStatus.Cancelled)]
    [InlineData(TaskExecutionStatus.AwaitingQa)]
    public void CanTransition_ShouldRejectEveryGenericTransitionOutOfReconciliationRequired(TaskExecutionStatus target)
    {
        TaskExecutionStateMachine.CanTransition(TaskExecutionStatus.ReconciliationRequired, target)
            .Should().BeFalse();
    }

    [Fact]
    public void EnsureTransition_ShouldThrowForIllegalTransition()
    {
        var act = () => TaskExecutionStateMachine.EnsureTransition(
            TaskExecutionStatus.Completed, TaskExecutionStatus.Ready);

        act.Should().Throw<InvalidOperationException>();
    }

    [Theory]
    [InlineData(TaskExecutionStatus.Completed)]
    [InlineData(TaskExecutionStatus.Cancelled)]
    [InlineData(TaskExecutionStatus.Failed)]
    public void IsTerminal_ShouldIdentifyImmutableTerminalStates(TaskExecutionStatus status)
    {
        TaskExecutionStateMachine.IsTerminal(status).Should().BeTrue();
    }
}
