namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Capabilities and hard limits declared for one provider/model pair.</summary>
public sealed record ModelProviderCapabilities
{
    public ModelProviderCapabilities(
        ModelProviderCapability supportedCapabilities,
        int? maximumContextTokens = null,
        int? maximumOutputTokens = null)
    {
        if ((supportedCapabilities & ~AllCapabilities) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(supportedCapabilities));
        }

        if (maximumContextTokens <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maximumContextTokens));
        }

        if (maximumOutputTokens <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maximumOutputTokens));
        }

        SupportedCapabilities = supportedCapabilities;
        MaximumContextTokens = maximumContextTokens;
        MaximumOutputTokens = maximumOutputTokens;
    }

    public ModelProviderCapability SupportedCapabilities { get; }

    public int? MaximumContextTokens { get; }

    public int? MaximumOutputTokens { get; }

    public bool Supports(ModelProviderCapability required) =>
        (SupportedCapabilities & required) == required;

    private const ModelProviderCapability AllCapabilities =
        ModelProviderCapability.ToolCalling |
        ModelProviderCapability.ParallelToolCalling |
        ModelProviderCapability.StructuredOutput |
        ModelProviderCapability.JsonSchemaOutput |
        ModelProviderCapability.Streaming |
        ModelProviderCapability.DeveloperMessages;
}
