using ArchenaAI.Common.Semantic.Kernel.Tasks;
namespace ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
/// <summary>A stable, descriptive responsibility assigned to an agent profile.</summary>
public sealed record AgentResponsibility
{
 public string Id {get;} public string Description {get;}
 public AgentResponsibility(string id,string description){Id=ContractValidation.RequiredIdentifier(id,nameof(id));Description=ContractValidation.RequiredText(description,nameof(description));}
}