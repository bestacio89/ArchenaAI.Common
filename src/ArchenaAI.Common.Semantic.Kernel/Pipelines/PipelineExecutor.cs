using Franz.Common.Mediator.Pipelines.Core;

namespace ArchenaAI.Common.Semantic.Kernel.Pipelines;

/// <summary>
/// Executes semantic kernel operations through the Franz-compatible pipeline.
/// </summary>
public sealed class PipelineExecutor : IPipelineExecutor
{
    private readonly IKernelPipelineBehavior[] _behaviors;

    public PipelineExecutor(IEnumerable<IKernelPipelineBehavior> behaviors)
    {
        _behaviors = behaviors?.ToArray()
            ?? throw new ArgumentNullException(nameof(behaviors));
    }

    /// <inheritdoc />
    public async Task<Task> Handle(
        Func<Task> request,
        Func<Task<Task>> next,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(next);

        cancellationToken.ThrowIfCancellationRequested();

        Func<Task> pipeline = request;

        foreach (var behavior in _behaviors.Reverse())
        {
            var previous = pipeline;
            pipeline = () => behavior.HandleAsync(previous, cancellationToken);
        }

        await pipeline().ConfigureAwait(false);

        return await next().ConfigureAwait(false);
    }

    /// <inheritdoc />
    public async Task<T> ExecuteAsync<T>(
        Func<Task<T>> executeAsync,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(executeAsync);
        cancellationToken.ThrowIfCancellationRequested();

        Func<Task<T>> pipeline = executeAsync;

        foreach (var behavior in _behaviors.Reverse())
        {
            var previous = pipeline;
            pipeline = () => behavior.HandleAsync(previous, cancellationToken);
        }

        return await pipeline().ConfigureAwait(false);
    }
}
