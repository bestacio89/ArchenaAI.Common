namespace ArchenaAI.Common.Semantic.Kernel.Context;

/// <summary>Explicitly scoped request for assembling task context; scope values are mandatory isolation boundaries.</summary>
public sealed record ContextRequest
{
    public string ProjectId { get; }
    public string RepositoryId { get; }
    public string TaskId { get; }
    public string AgentProfileId { get; }
    public string CorrelationId { get; }
    public string SourceRevision { get; }
    public string Objective { get; }
    public ContextBudget Budget { get; }

    public ContextRequest(string projectId, string repositoryId, string taskId, string agentProfileId,
        string correlationId, string sourceRevision, string objective, ContextBudget budget)
    {
        ProjectId = Required(projectId, nameof(projectId));
        RepositoryId = Required(repositoryId, nameof(repositoryId));
        TaskId = Required(taskId, nameof(taskId));
        AgentProfileId = Required(agentProfileId, nameof(agentProfileId));
        CorrelationId = Required(correlationId, nameof(correlationId));
        SourceRevision = Required(sourceRevision, nameof(sourceRevision));
        Objective = Required(objective, nameof(objective));
        Budget = budget ?? throw new ArgumentNullException(nameof(budget));
    }

    private static string Required(string value, string name) =>
        string.IsNullOrWhiteSpace(value) ? throw new ArgumentException("A non-empty scope value is required.", name) : value.Trim();
}
