namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Provider-neutral generation limits and sampling options.</summary>
public sealed record ModelGenerationOptions
{
    public ModelGenerationOptions(
        int maximumOutputTokens,
        double? temperature = null,
        double? topP = null)
    {
        if (maximumOutputTokens <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maximumOutputTokens));
        }

        if (temperature is { } temperatureValue &&
            (!double.IsFinite(temperatureValue) || temperatureValue < 0))
        {
            throw new ArgumentOutOfRangeException(nameof(temperature));
        }

        if (topP is { } topPValue &&
            (!double.IsFinite(topPValue) || topPValue is <= 0 or > 1))
        {
            throw new ArgumentOutOfRangeException(nameof(topP));
        }

        MaximumOutputTokens = maximumOutputTokens;
        Temperature = temperature;
        TopP = topP;
    }

    public int MaximumOutputTokens { get; }

    public double? Temperature { get; }

    public double? TopP { get; }
}
