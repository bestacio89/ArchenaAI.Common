namespace ArchenaAI.Common.Semantic.Kernel.Tasks;
/// <summary>A named reference to task input without embedding arbitrary executable objects.</summary>
public sealed record TaskInputReference
{
 public string Name {get;} public string Reference {get;} public string MediaType {get;}
 public TaskInputReference(string name,string reference,string mediaType){Name=ContractValidation.RequiredText(name,nameof(name));Reference=ContractValidation.RequiredText(reference,nameof(reference));MediaType=ContractValidation.RequiredText(mediaType,nameof(mediaType));}
}