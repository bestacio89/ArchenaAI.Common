using ArchenaAI.Common.MCP.Abstractions;
using ArchenaAI.Common.MCP.Models;

namespace ArchenaAI.Common.Semantic.Runtime.Identity;

/// <summary>Trusted actor and authority resolved from authenticated host state.</summary>
public sealed record ActionExecutionIdentity
{
    public required string ActorId { get; init; }
    public string? AgentId { get; init; }
    public required IAuthorityToken Authority { get; init; }
    public required McpRuntimeProfile RuntimeProfile { get; init; }
    /// <summary>Opaque approval evidence supplied by a trusted approval subsystem.</summary>
    public object? ApprovalEvidence { get; init; }
}