namespace ArchenaAI.Common.Semantic.Kernel.Tasks;
/// <summary>A verifiable condition required for task acceptance.</summary>
public sealed record TaskAcceptanceCriterion
{
 public string Id {get;} public string Description {get;} public string VerificationMethod {get;}
 public TaskAcceptanceCriterion(string id,string description,string verificationMethod){Id=ContractValidation.RequiredIdentifier(id,nameof(id));Description=ContractValidation.RequiredText(description,nameof(description));VerificationMethod=ContractValidation.RequiredText(verificationMethod,nameof(verificationMethod));}
}