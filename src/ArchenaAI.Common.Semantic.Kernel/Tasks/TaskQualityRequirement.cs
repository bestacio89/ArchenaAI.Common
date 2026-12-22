using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
namespace ArchenaAI.Common.Semantic.Kernel.Tasks;
/// <summary>Mandatory QA checkpoint. Its required role cannot be downgraded by task authors.</summary>
public sealed record TaskQualityRequirement
{
 public TaskQualityGate Gate {get;} public string Description {get;} public AgentRole RequiredRole=>AgentRole.QaLead; public bool IsMandatory=>true;
 public TaskQualityRequirement(TaskQualityGate gate,string description){if(!Enum.IsDefined(gate))throw new ArgumentOutOfRangeException(nameof(gate),gate,"The quality gate is not defined.");Gate=gate;Description=ContractValidation.RequiredText(description,nameof(description));}
}