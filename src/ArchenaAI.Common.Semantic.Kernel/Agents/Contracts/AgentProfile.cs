using ArchenaAI.Common.Semantic.Kernel.Tasks;
namespace ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
/// <summary>Immutable descriptive specialist contract. It never grants runtime capabilities, authority or approval.</summary>
public sealed class AgentProfile
{
 public string Id {get;} public string DisplayName {get;} public AgentRole Role {get;} public string Mission {get;}
 public IReadOnlyList<AgentResponsibility> Responsibilities {get;} public IReadOnlyList<AgentBoundary> Boundaries {get;}
 public IReadOnlyList<AgentRole> RequiredCollaborators {get;} public IReadOnlyList<string> DeliverableTypes {get;}
 public bool RequiresQaParticipation=>true;
 public AgentProfile(string id,string displayName,AgentRole role,string mission,IEnumerable<AgentResponsibility> responsibilities,IEnumerable<AgentBoundary> boundaries,IEnumerable<AgentRole>? requiredCollaborators=null,IEnumerable<string>? deliverableTypes=null)
 {
  Id=ContractValidation.RequiredIdentifier(id,nameof(id));DisplayName=ContractValidation.RequiredText(displayName,nameof(displayName));Mission=ContractValidation.RequiredText(mission,nameof(mission));
  if(!Enum.IsDefined(role))throw new ArgumentOutOfRangeException(nameof(role),role,"The agent role is not defined.");Role=role;
  Responsibilities=ContractValidation.RequiredUniqueItems(responsibilities,static x=>x.Id,nameof(responsibilities));Boundaries=ContractValidation.RequiredUniqueItems(boundaries,static x=>x.Id,nameof(boundaries));
  RequiredCollaborators=ContractValidation.OptionalUniqueItems(requiredCollaborators,nameof(requiredCollaborators));DeliverableTypes=ContractValidation.OptionalUniqueTextItems(deliverableTypes,nameof(deliverableTypes));
 }
}