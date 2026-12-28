namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Normalized completion outcomes. Unknown provider values must remain Unknown.</summary>
public enum ModelFinishReason
{
    Unknown,
    Completed,
    ToolCalls,
    OutputLimit,
    ContentFiltered
}
