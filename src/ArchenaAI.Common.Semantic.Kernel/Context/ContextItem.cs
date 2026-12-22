namespace ArchenaAI.Common.Semantic.Kernel.Context;

/// <summary>Immutable context content with explicit provenance and isolation scope.</summary>
public sealed record ContextItem
{
    public string Id { get; }
    public string SourceId { get; }
    public string ProjectId { get; }
    public string RepositoryId { get; }
    public string TaskId { get; }
    public string AgentProfileId { get; }
    public string SourceRevision { get; }
    public string Content { get; }
    public int Priority { get; }
    public bool IsMandatory { get; }

    public ContextItem(string id, string sourceId, string projectId, string repositoryId, string taskId,
        string agentProfileId, string sourceRevision, string content, int priority, bool isMandatory = false)
    {
        Id = Required(id, nameof(id)); SourceId = Required(sourceId, nameof(sourceId));
        ProjectId = Required(projectId, nameof(projectId)); RepositoryId = Required(repositoryId, nameof(repositoryId));
        TaskId = Required(taskId, nameof(taskId)); AgentProfileId = Required(agentProfileId, nameof(agentProfileId));
        SourceRevision = Required(sourceRevision, nameof(sourceRevision)); Content = Required(content, nameof(content));
        if (priority < 0) throw new ArgumentOutOfRangeException(nameof(priority));
        Priority = priority; IsMandatory = isMandatory;
    }

    private static string Required(string value, string name) =>
        string.IsNullOrWhiteSpace(value) ? throw new ArgumentException("A non-empty value is required.", name) : value.Trim();
}
