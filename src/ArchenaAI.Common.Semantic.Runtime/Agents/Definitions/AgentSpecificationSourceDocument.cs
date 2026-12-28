namespace ArchenaAI.Common.Semantic.Runtime.Agents.Definitions;

/// <summary>Raw Markdown content supplied by a host-owned, authenticated specification source.</summary>
public sealed record AgentSpecificationSourceDocument(string SourceId, string Content);
