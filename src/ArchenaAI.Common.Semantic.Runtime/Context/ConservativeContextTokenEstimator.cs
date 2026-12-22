namespace ArchenaAI.Common.Semantic.Runtime.Context;

/// <summary>Conservative provider-neutral estimate. Hosts should replace it with a provider tokenizer when available.</summary>
public sealed class ConservativeContextTokenEstimator : IContextTokenEstimator
{
    public int EstimateTokens(string content)
    {
        ArgumentNullException.ThrowIfNull(content);
        if (content.Length == 0) return 0;
        return checked((content.Length + 2) / 3);
    }
}
