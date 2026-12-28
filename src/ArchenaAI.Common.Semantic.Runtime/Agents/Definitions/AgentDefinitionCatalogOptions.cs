namespace ArchenaAI.Common.Semantic.Runtime.Agents.Definitions;

/// <summary>Validation policy for loading the A6 specialist definition catalogue.</summary>
public sealed class AgentDefinitionCatalogOptions
{
    public bool RequireCompleteSpecialistCatalogue { get; set; } = true;
    public bool ValidateInstructionStructure { get; set; } = true;

    public IReadOnlyList<string> RequiredProfileIds { get; set; } =
    [
        "business-analyst", "qa-lead", "software-architect", "dba",
        "backend-developer", "frontend-developer", "fullstack-developer",
        "ai-engineer", "devops-engineer", "project-manager"
    ];
}
