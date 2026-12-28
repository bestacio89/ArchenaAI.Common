namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Capabilities an adapter can explicitly guarantee for a particular model.</summary>
[Flags]
public enum ModelProviderCapability
{
    None = 0,
    ToolCalling = 1 << 0,
    ParallelToolCalling = 1 << 1,
    StructuredOutput = 1 << 2,
    JsonSchemaOutput = 1 << 3,
    Streaming = 1 << 4,
    DeveloperMessages = 1 << 5
}
