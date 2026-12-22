using System;
using System.Threading;
using System.Threading.Tasks;
using ArchenaAI.Common.Semantic.Kernel.Pipelines;
using ArchenaAI.Common.Semantic.Kernel.Planning;
using Microsoft.Extensions.Logging;

namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>Submits string-based LLM action proposals to the governed planner.</summary>
public sealed class LLMActionPipelineBehavior : IKernelPipelineBehavior
{
    private readonly LLMActionPlanner _planner;
    private readonly ILogger<LLMActionPipelineBehavior> _logger;

    public LLMActionPipelineBehavior(LLMActionPlanner planner, ILogger<LLMActionPipelineBehavior> logger)
    {
        _planner = planner ?? throw new ArgumentNullException(nameof(planner));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public Task HandleAsync(Func<Task> execute, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(execute);
        cancellationToken.ThrowIfCancellationRequested();
        return execute();
    }

    public async Task<T> HandleAsync<T>(Func<Task<T>> execute, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(execute);
        cancellationToken.ThrowIfCancellationRequested();

        var result = await execute().ConfigureAwait(false);
        if (result is not string raw)
            return result;

        var correlationId = Guid.CreateVersion7().ToString("N");
        _logger.LogDebug(
            "Inspecting LLM output for governed action proposals (correlation {CorrelationId})",
            correlationId);

        var processed = await _planner.ProcessAsync(raw, correlationId, cancellationToken).ConfigureAwait(false);
        if (ReferenceEquals(processed, raw))
            return result;

        if (typeof(T) == typeof(string))
            return (T)(object)processed;

        return result;
    }
}