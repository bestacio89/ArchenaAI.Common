using ArchenaAI.Common.MCP.Abstractions;
using ArchenaAI.Common.MCP.Models;
using ArchenaAI.Common.Semantic.Runtime.Approvals;

namespace ArchenaAI.Common.Semantic.Runtime.Identity;

/// <summary>Trusted actor and authority resolved from authenticated host state.</summary>
public sealed record ActionExecutionIdentity
{
    public required string ActorId { get; init; }
    public string? AgentId { get; init; }
    public required IAuthorityToken Authority { get; init; }
    public required McpRuntimeProfile RuntimeProfile { get; init; }
    /// <summary>Typed evidence from the trusted approval subsystem; never accepted from LLM arguments.</summary>
    public ApprovalEvidence? ApprovalEvidence { get; init; }
}
