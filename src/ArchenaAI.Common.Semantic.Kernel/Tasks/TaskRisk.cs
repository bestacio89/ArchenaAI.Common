namespace ArchenaAI.Common.Semantic.Kernel.Tasks;
/// <summary>A risk identified during task planning or delivery.</summary>
public sealed record TaskRisk
{
 public string Id {get;} public string Description {get;} public TaskRiskLevel Level {get;} public string Mitigation {get;}
 public TaskRisk(string id,string description,TaskRiskLevel level,string mitigation){Id=ContractValidation.RequiredIdentifier(id,nameof(id));Description=ContractValidation.RequiredText(description,nameof(description));Mitigation=ContractValidation.RequiredText(mitigation,nameof(mitigation));if(!Enum.IsDefined(level))throw new ArgumentOutOfRangeException(nameof(level),level,"The risk level is not defined.");Level=level;}
}