namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>Declares the security and architectural metadata required before an action can execute.</summary>
public sealed record ActionGovernanceDescriptor
{
    public required string ActionId { get; init; }
    public required string CapabilityId { get; init; }
    public required string OriginComponent { get; init; }
    public required string TargetComponent { get; init; }
    public required string OriginLayer { get; init; }
    public required string TargetLayer { get; init; }
    public required IReadOnlySet<string> ResponsibilityDomains { get; init; }
    public bool RequiresHumanApproval { get; init; }
    public string RiskClassification { get; init; } = "Unclassified";
}