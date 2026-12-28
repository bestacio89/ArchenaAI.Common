namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Typed events emitted by a provider adapter while streaming one model response.</summary>
public enum ModelStreamUpdateKind
{
    TextDelta,
    ToolCallProposal,
    Completed
}
