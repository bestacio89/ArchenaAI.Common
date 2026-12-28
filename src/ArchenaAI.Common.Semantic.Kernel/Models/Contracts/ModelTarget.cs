namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Identifies one configured provider and model without coupling Kernel to a vendor SDK.</summary>
public sealed record ModelTarget
{
    public ModelTarget(string providerId, string modelId)
    {
        ProviderId = ModelProviderIdentifier.Normalize(providerId);
        ArgumentException.ThrowIfNullOrWhiteSpace(modelId);
        ModelId = modelId.Trim();
    }

    public string ProviderId { get; }

    public string ModelId { get; }
}
