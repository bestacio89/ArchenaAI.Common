using ArchenaAI.Common.Semantic.Kernel.Pipelines;
using FluentAssertions;

namespace ArchenaAI.Common.Semantic.Kernel.Tests.Pipelines;

public sealed class PipelineExecutorTests
{
    [Fact]
    public async Task ExecuteAsync_ShouldInvokeOperationExactlyOnce_AndReturnItsResult()
    {
        var invocationCount = 0;
        var executor = new PipelineExecutor([]);

        var result = await executor.ExecuteAsync(async () =>
        {
            invocationCount++;
            await Task.Yield();
            return "completed";
        });

        result.Should().Be("completed");
        invocationCount.Should().Be(1);
    }

    [Fact]
    public async Task ExecuteAsync_ShouldWrapOperationInRegistrationOrder()
    {
        var events = new List<string>();
        var executor = new PipelineExecutor(
        [
            new RecordingBehavior("outer", events),
            new RecordingBehavior("inner", events)
        ]);

        var result = await executor.ExecuteAsync(async () =>
        {
            events.Add("operation");
            await Task.Yield();
            return "result";
        });

        result.Should().Be("result");
        events.Should().Equal(
            "outer:before",
            "inner:before",
            "operation",
            "inner:after",
            "outer:after");
    }

    [Fact]
    public async Task ExecuteAsync_ShouldPropagateOperationExceptions_WithoutReinvokingOperation()
    {
        var invocationCount = 0;
        var expectedException = new InvalidOperationException("operation failed");
        var executor = new PipelineExecutor(
        [
            new RecordingBehavior("outer", [])
        ]);

        var act = () => executor.ExecuteAsync<int>(async () =>
        {
            invocationCount++;
            await Task.Yield();
            throw expectedException;
        });

        var exception = await act.Should().ThrowAsync<InvalidOperationException>();

        exception.Which.Should().BeSameAs(expectedException);
        invocationCount.Should().Be(1);
    }

    [Fact]
    public async Task ExecuteAsync_ShouldNotInvokeOperation_WhenCancellationWasRequestedBeforeExecution()
    {
        using var cancellationSource = new CancellationTokenSource();
        cancellationSource.Cancel();

        var invocationCount = 0;
        var executor = new PipelineExecutor([]);

        var act = () => executor.ExecuteAsync(async () =>
        {
            invocationCount++;
            await Task.Yield();
            return "unexpected";
        }, cancellationSource.Token);

        await act.Should().ThrowAsync<OperationCanceledException>();
        invocationCount.Should().Be(0);
    }

    [Fact]
    public async Task ExecuteAsync_ShouldNotInvokeDownstreamOperation_WhenBehaviorShortCircuits()
    {
        var invocationCount = 0;
        var executor = new PipelineExecutor(
        [
            new ShortCircuitBehavior<string>("intercepted")
        ]);

        var result = await executor.ExecuteAsync(async () =>
        {
            invocationCount++;
            await Task.Yield();
            return "operation";
        });

        result.Should().Be("intercepted");
        invocationCount.Should().Be(0);
    }

    [Fact]
    public async Task ExecuteAsync_ShouldRejectNullOperation()
    {
        var executor = new PipelineExecutor([]);

        var act = () => executor.ExecuteAsync<string>(null!);

        await act.Should().ThrowAsync<ArgumentNullException>()
            .WithParameterName("executeAsync");
    }

    private sealed class RecordingBehavior : IKernelPipelineBehavior
    {
        private readonly string _name;
        private readonly List<string> _events;

        public RecordingBehavior(string name, List<string> events)
        {
            _name = name;
            _events = events;
        }

        public async Task HandleAsync(
            Func<Task> execute,
            CancellationToken cancellationToken = default)
        {
            _events.Add($"{_name}:before");
            await execute().ConfigureAwait(false);
            _events.Add($"{_name}:after");
        }

        public async Task<T> HandleAsync<T>(
            Func<Task<T>> execute,
            CancellationToken cancellationToken = default)
        {
            _events.Add($"{_name}:before");
            var result = await execute().ConfigureAwait(false);
            _events.Add($"{_name}:after");
            return result;
        }
    }

    private sealed class ShortCircuitBehavior<T> : IKernelPipelineBehavior
    {
        private readonly T _result;

        public ShortCircuitBehavior(T result)
        {
            _result = result;
        }

        public Task HandleAsync(
            Func<Task> execute,
            CancellationToken cancellationToken = default) =>
            execute();

        public async Task<TValue> HandleAsync<TValue>(
            Func<Task<TValue>> execute,
            CancellationToken cancellationToken = default)
        {
            if (typeof(TValue) != typeof(T))
            {
                return await execute().ConfigureAwait(false);
            }

            await Task.Yield();
            return (TValue)(object?)_result!;
        }
    }
}
