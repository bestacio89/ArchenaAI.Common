namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Validates task-level human authority using trusted host identity and policy sources.</summary>
public interface ITaskAuthorityDecisionValidator
{
    ValueTask<bool> ValidateQaAuthorityAsync(
        TaskAuthorityDecisionEvidence decision,
        CancellationToken cancellationToken);
}
