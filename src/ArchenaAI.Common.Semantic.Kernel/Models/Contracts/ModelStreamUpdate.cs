namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>One normalized streaming event. Tool-call events contain complete proposals, never partial JSON.</summary>
public sealed record ModelStreamUpdate
{
    private ModelStreamUpdate(
        ModelStreamUpdateKind kind,
        string? textDelta,
        ModelToolCallProposal? toolCall,
        ModelFinishReason? finishReason,
        ModelUsage? usage)
    {
        Kind = kind;
        TextDelta = textDelta;
        ToolCall = toolCall;
        FinishReason = finishReason;
        Usage = usage;
    }

    public ModelStreamUpdateKind Kind { get; }

    public string? TextDelta { get; }

    public ModelToolCallProposal? ToolCall { get; }

    public ModelFinishReason? FinishReason { get; }

    public ModelUsage? Usage { get; }

    public static ModelStreamUpdate CreateTextDelta(string textDelta)
    {
        ArgumentException.ThrowIfNullOrEmpty(textDelta);
        return new ModelStreamUpdate(ModelStreamUpdateKind.TextDelta, textDelta, null, null, null);
    }

    public static ModelStreamUpdate CreateToolCallProposal(ModelToolCallProposal toolCall)
    {
        ArgumentNullException.ThrowIfNull(toolCall);
        return new ModelStreamUpdate(ModelStreamUpdateKind.ToolCallProposal, null, toolCall, null, null);
    }

    public static ModelStreamUpdate CreateCompleted(ModelFinishReason finishReason, ModelUsage? usage = null)
    {
        if (!Enum.IsDefined(finishReason))
        {
            throw new ArgumentOutOfRangeException(nameof(finishReason));
        }

        return new ModelStreamUpdate(ModelStreamUpdateKind.Completed, null, null, finishReason, usage);
    }
}
