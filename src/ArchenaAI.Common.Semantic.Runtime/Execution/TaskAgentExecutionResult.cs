namespace ArchenaAI.Common.Semantic.Runtime.Execution;

/// <summary>Outcome reported by the host-provided specialist executor.</summary>
public sealed record TaskAgentExecutionResult
{
    public required bool Succeeded { get; init; }
    public required bool SideEffectsMayHaveOccurred { get; init; }
    public string? OutputReference { get; init; }
    public string? FailureCode { get; init; }
    public string? FailureReason { get; init; }
}
