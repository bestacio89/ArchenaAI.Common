namespace ArchenaAI.Common.Semantic.Kernel.Tasks;
/// <summary>A required human decision point associated with a structured task.</summary>
public sealed record TaskAuthorityRequirement
{
 public string Id {get;} public HumanAuthorityRole AuthorityRole {get;} public string DecisionDescription {get;} public bool RequiredBeforeExecution {get;}
 public TaskAuthorityRequirement(string id,HumanAuthorityRole authorityRole,string decisionDescription,bool requiredBeforeExecution){Id=ContractValidation.RequiredIdentifier(id,nameof(id));DecisionDescription=ContractValidation.RequiredText(decisionDescription,nameof(decisionDescription));if(!Enum.IsDefined(authorityRole))throw new ArgumentOutOfRangeException(nameof(authorityRole),authorityRole,"The authority role is not defined.");AuthorityRole=authorityRole;RequiredBeforeExecution=requiredBeforeExecution;}
}