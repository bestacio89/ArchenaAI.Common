using ArchenaAI.Common.Semantic.Kernel.Tasks;
namespace ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
/// <summary>An explicit activity or decision that an agent profile must not own.</summary>
public sealed record AgentBoundary
{
 public string Id {get;} public string Description {get;}
 public AgentBoundary(string id,string description){Id=ContractValidation.RequiredIdentifier(id,nameof(id));Description=ContractValidation.RequiredText(description,nameof(description));}
}