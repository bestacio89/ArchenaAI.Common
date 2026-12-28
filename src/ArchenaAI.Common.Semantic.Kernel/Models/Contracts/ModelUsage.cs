namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Optional provider-reported token usage. Values are not inferred when a provider omits them.</summary>
public sealed record ModelUsage
{
    public ModelUsage(int? inputTokens = null, int? outputTokens = null, int? totalTokens = null)
    {
        if (inputTokens < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(inputTokens));
        }

        if (outputTokens < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(outputTokens));
        }

        if (totalTokens < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(totalTokens));
        }

        InputTokens = inputTokens;
        OutputTokens = outputTokens;
        TotalTokens = totalTokens;
    }

    public int? InputTokens { get; }

    public int? OutputTokens { get; }

    public int? TotalTokens { get; }
}
