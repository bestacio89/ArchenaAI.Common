namespace ArchenaAI.Common.Semantic.Runtime.Agents.Definitions;

/// <summary>Host-owned source for specialist Markdown; paths and storage remain outside the Kernel.</summary>
public interface IAgentSpecificationSource
{
    ValueTask<IReadOnlyList<AgentSpecificationSourceDocument>> LoadAsync(CancellationToken cancellationToken);
}
