namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Immutable, bounded request sent by Runtime to a selected model provider adapter.</summary>
public sealed record ModelRequest
{
    public ModelRequest(
        ModelTarget target,
        string correlationId,
        IEnumerable<ModelMessage> messages,
        ModelGenerationOptions generation,
        IEnumerable<ModelToolDefinition>? tools = null,
        ModelProviderCapability requiredCapabilities = ModelProviderCapability.None)
    {
        ArgumentNullException.ThrowIfNull(target);
        ArgumentException.ThrowIfNullOrWhiteSpace(correlationId);
        ArgumentNullException.ThrowIfNull(messages);
        ArgumentNullException.ThrowIfNull(generation);

        var messageSnapshot = messages.ToArray();
        if (messageSnapshot.Length == 0 || messageSnapshot.Any(message => message is null))
        {
            throw new ArgumentException("A model request must contain at least one non-null message.", nameof(messages));
        }

        if ((requiredCapabilities & ~AllCapabilities) != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(requiredCapabilities));
        }

        var toolSnapshot = tools?.ToArray() ?? [];
        if (toolSnapshot.Any(tool => tool is null) ||
            toolSnapshot.Select(tool => tool.Name).Distinct(StringComparer.Ordinal).Count() != toolSnapshot.Length)
        {
            throw new ArgumentException("Tool definitions must be non-null and have unique names.", nameof(tools));
        }

        if (toolSnapshot.Length > 0 &&
            (requiredCapabilities & ModelProviderCapability.ToolCalling) == 0)
        {
            requiredCapabilities |= ModelProviderCapability.ToolCalling;
        }

        Target = target;
        CorrelationId = correlationId;
        Messages = Array.AsReadOnly(messageSnapshot);
        Generation = generation;
        Tools = Array.AsReadOnly(toolSnapshot);
        RequiredCapabilities = requiredCapabilities;
    }

    public ModelTarget Target { get; }

    public string CorrelationId { get; }

    public IReadOnlyList<ModelMessage> Messages { get; }

    public ModelGenerationOptions Generation { get; }

    public IReadOnlyList<ModelToolDefinition> Tools { get; }

    public ModelProviderCapability RequiredCapabilities { get; }

    private const ModelProviderCapability AllCapabilities =
        ModelProviderCapability.ToolCalling |
        ModelProviderCapability.ParallelToolCalling |
        ModelProviderCapability.StructuredOutput |
        ModelProviderCapability.JsonSchemaOutput |
        ModelProviderCapability.Streaming |
        ModelProviderCapability.DeveloperMessages;
}
