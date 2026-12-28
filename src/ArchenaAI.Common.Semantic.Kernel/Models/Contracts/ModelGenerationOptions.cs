using System.Text.Json;

namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Provider-neutral generation limits, sampling options and optional JSON schema output.</summary>
public sealed record ModelGenerationOptions
{
    public ModelGenerationOptions(
        int maximumOutputTokens,
        double? temperature = null,
        double? topP = null,
        JsonElement? jsonSchema = null)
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

        if (jsonSchema.HasValue && jsonSchema.Value.ValueKind != JsonValueKind.Object)
        {
            throw new ArgumentException("Structured output schema must be a JSON object.", nameof(jsonSchema));
        }

        MaximumOutputTokens = maximumOutputTokens;
        Temperature = temperature;
        TopP = topP;
        JsonSchema = jsonSchema?.Clone();
    }

    public int MaximumOutputTokens { get; }

    public double? Temperature { get; }

    public double? TopP { get; }

    public JsonElement? JsonSchema { get; }
}
