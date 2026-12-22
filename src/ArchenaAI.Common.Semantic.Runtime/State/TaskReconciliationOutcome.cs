namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Trusted disposition of an execution whose external side-effect outcome was previously unknown.</summary>
public enum TaskReconciliationOutcome
{
    SafeToRetry,
    ExecutionCompleted,
    ExecutionFailed
}
