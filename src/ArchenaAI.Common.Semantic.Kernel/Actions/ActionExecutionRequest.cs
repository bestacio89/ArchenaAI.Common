namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>LLM-independent action proposal. Trusted identity is resolved by the host.</summary>
public sealed record ActionExecutionRequest
{
    public required string ActionName { get; init; }
    public required string Input { get; init; }
    public required IReadOnlyDictionary<string, object?> Arguments { get; init; }
    public required string CorrelationId { get; init; }
}