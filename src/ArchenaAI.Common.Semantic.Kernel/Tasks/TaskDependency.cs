namespace ArchenaAI.Common.Semantic.Kernel.Tasks;
/// <summary>A prerequisite task that must be satisfied before this task can proceed.</summary>
public sealed record TaskDependency
{
 public string PrerequisiteTaskId {get;} public string CompletionCondition {get;}
 public TaskDependency(string prerequisiteTaskId,string completionCondition){PrerequisiteTaskId=ContractValidation.RequiredIdentifier(prerequisiteTaskId,nameof(prerequisiteTaskId));CompletionCondition=ContractValidation.RequiredText(completionCondition,nameof(completionCondition));}
}