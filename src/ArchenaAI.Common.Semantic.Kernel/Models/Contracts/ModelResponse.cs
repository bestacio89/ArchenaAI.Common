namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Immutable normalized result returned by a provider adapter.</summary>
public sealed record ModelResponse
{
    public ModelResponse(
        ModelTarget target,
        string? responseId,
        string content,
        ModelFinishReason finishReason,
        ModelUsage? usage = null,
        IEnumerable<ModelToolCallProposal>? toolCalls = null)
    {
        ArgumentNullException.ThrowIfNull(target);
        ArgumentNullException.ThrowIfNull(content);

        if (!Enum.IsDefined(finishReason))
        {
            throw new ArgumentOutOfRangeException(nameof(finishReason));
        }

        var toolCallSnapshot = toolCalls?.ToArray() ?? [];
        if (toolCallSnapshot.Any(toolCall => toolCall is null) ||
            toolCallSnapshot.Select(toolCall => toolCall.CallId).Distinct(StringComparer.Ordinal).Count() != toolCallSnapshot.Length)
        {
            throw new ArgumentException("Tool call proposals must be non-null and have unique call identifiers.", nameof(toolCalls));
        }

        if (finishReason == ModelFinishReason.ToolCalls && toolCallSnapshot.Length == 0)
        {
            throw new ArgumentException("A tool-call finish reason requires at least one tool-call proposal.", nameof(toolCalls));
        }

        Target = target;
        ResponseId = responseId;
        Content = content;
        FinishReason = finishReason;
        Usage = usage;
        ToolCalls = Array.AsReadOnly(toolCallSnapshot);
    }

    public ModelTarget Target { get; }

    public string? ResponseId { get; }

    public string Content { get; }

    public ModelFinishReason FinishReason { get; }

    public ModelUsage? Usage { get; }

    public IReadOnlyList<ModelToolCallProposal> ToolCalls { get; }
}
