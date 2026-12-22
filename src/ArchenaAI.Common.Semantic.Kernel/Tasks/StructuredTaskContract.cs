using System.Collections.ObjectModel;
using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
namespace ArchenaAI.Common.Semantic.Kernel.Tasks;
/// <summary>Immutable, versioned specification of work. It is not workflow state or an execution grant.</summary>
public sealed class StructuredTaskContract
{
 private static readonly TaskQualityGate[] MandatoryQualityGates=Enum.GetValues<TaskQualityGate>();
 public string Id {get;} public int Version {get;} public string CorrelationId {get;} public string? ParentTaskId {get;}
 public string Objective {get;} public string Description {get;} public AgentRole ResponsibleRole {get;} public string? AssignedAgentProfileId {get;}
 public IReadOnlyList<TaskInputReference> Inputs {get;} public IReadOnlyList<TaskDeliverable> Deliverables {get;}
 public IReadOnlyList<TaskAcceptanceCriterion> AcceptanceCriteria {get;} public IReadOnlyList<TaskDependency> Dependencies {get;}
 public IReadOnlyList<TaskConstraint> Constraints {get;} public IReadOnlyList<TaskRisk> Risks {get;}
 public IReadOnlyList<TaskQualityRequirement> QualityRequirements {get;} public IReadOnlyList<TaskAuthorityRequirement> AuthorityRequirements {get;}
 public StructuredTaskContract(string id,int version,string correlationId,string objective,string description,AgentRole responsibleRole,
  IEnumerable<TaskInputReference>? inputs,IEnumerable<TaskDeliverable> deliverables,IEnumerable<TaskAcceptanceCriterion> acceptanceCriteria,
  IEnumerable<TaskQualityRequirement> qualityRequirements,IEnumerable<TaskDependency>? dependencies=null,IEnumerable<TaskConstraint>? constraints=null,
  IEnumerable<TaskRisk>? risks=null,IEnumerable<TaskAuthorityRequirement>? authorityRequirements=null,string? parentTaskId=null,string? assignedAgentProfileId=null)
 {
  Id=ContractValidation.RequiredIdentifier(id,nameof(id));if(version<=0)throw new ArgumentOutOfRangeException(nameof(version),version,"Contract version must be positive.");Version=version;
  CorrelationId=ContractValidation.RequiredIdentifier(correlationId,nameof(correlationId));ParentTaskId=OptionalIdentifier(parentTaskId,nameof(parentTaskId));
  Objective=ContractValidation.RequiredText(objective,nameof(objective));Description=ContractValidation.RequiredText(description,nameof(description));
  if(!Enum.IsDefined(responsibleRole))throw new ArgumentOutOfRangeException(nameof(responsibleRole),responsibleRole,"The responsible role is not defined.");ResponsibleRole=responsibleRole;
  AssignedAgentProfileId=OptionalIdentifier(assignedAgentProfileId,nameof(assignedAgentProfileId));
  Inputs=OptionalItems(inputs,nameof(inputs));
  Deliverables=ContractValidation.RequiredUniqueItems(deliverables,static x=>x.Id,nameof(deliverables));
  AcceptanceCriteria=ContractValidation.RequiredUniqueItems(acceptanceCriteria,static x=>x.Id,nameof(acceptanceCriteria));
  QualityRequirements=ContractValidation.RequiredUniqueItems(qualityRequirements,static x=>x.Gate.ToString(),nameof(qualityRequirements));
  var supplied=QualityRequirements.Select(x=>x.Gate).ToHashSet();var missing=MandatoryQualityGates.Where(x=>!supplied.Contains(x)).ToArray();
  if(missing.Length>0)throw new ArgumentException($"Every task must define all mandatory QA lifecycle gates. Missing: {string.Join(", ",missing)}.",nameof(qualityRequirements));
  Dependencies=OptionalUniqueItems(dependencies,static x=>x.PrerequisiteTaskId,nameof(dependencies));
  if(Dependencies.Any(x=>string.Equals(x.PrerequisiteTaskId,Id,StringComparison.OrdinalIgnoreCase)))throw new ArgumentException("A task cannot depend on itself.",nameof(dependencies));
  Constraints=OptionalItems(constraints,nameof(constraints));Risks=OptionalUniqueItems(risks,static x=>x.Id,nameof(risks));
  AuthorityRequirements=OptionalUniqueItems(authorityRequirements,static x=>x.Id,nameof(authorityRequirements));
 }
 private static string? OptionalIdentifier(string? value,string name)=>string.IsNullOrWhiteSpace(value)?null:ContractValidation.RequiredIdentifier(value,name);
 private static IReadOnlyList<T> OptionalItems<T>(IEnumerable<T>? values,string name){var items=values?.ToArray()??[];if(items.Any(x=>x is null))throw new ArgumentException("Collections cannot contain null items.",name);return new ReadOnlyCollection<T>(items);}
 private static IReadOnlyList<T> OptionalUniqueItems<T>(IEnumerable<T>? values,Func<T,string> key,string name){var items=values?.ToArray()??[];return items.Length==0?Array.Empty<T>():ContractValidation.RequiredUniqueItems(items,key,name);}
}