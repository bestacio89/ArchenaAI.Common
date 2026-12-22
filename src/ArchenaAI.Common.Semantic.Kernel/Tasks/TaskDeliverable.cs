namespace ArchenaAI.Common.Semantic.Kernel.Tasks;
/// <summary>An expected output artifact of a structured task.</summary>
public sealed record TaskDeliverable
{
 public string Id {get;} public string Description {get;} public string MediaType {get;}
 public TaskDeliverable(string id,string description,string mediaType){Id=ContractValidation.RequiredIdentifier(id,nameof(id));Description=ContractValidation.RequiredText(description,nameof(description));MediaType=ContractValidation.RequiredText(mediaType,nameof(mediaType));}
}