namespace ArchenaAI.Common.Semantic.Kernel.Tasks;
/// <summary>A technical, business, regulatory, or operational task constraint.</summary>
public sealed record TaskConstraint
{
 public string Category {get;} public string Description {get;}
 public TaskConstraint(string category,string description){Category=ContractValidation.RequiredText(category,nameof(category));Description=ContractValidation.RequiredText(description,nameof(description));}
}