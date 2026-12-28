namespace ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;

/// <summary>Read-only view of the validated specialist definition catalogue.</summary>
public interface IAgentDefinitionCatalog
{
    IReadOnlyList<AgentDefinition> GetAll();
    bool TryGet(string profileId, out AgentDefinition? definition);
    AgentDefinition GetRequired(string profileId);
}
