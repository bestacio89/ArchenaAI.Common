namespace ArchenaAI.Common.Semantic.Runtime.Scheduling;

/// <summary>Hard bounds applied by the Runtime scheduler and execution engine.</summary>
public sealed class TaskExecutionOptions
{
    public int MaxConcurrentExecutions { get; set; } = 4;
    public TimeSpan ExecutionTimeout { get; set; } = TimeSpan.FromMinutes(30);
    public TimeSpan ExecutionLeaseDuration { get; set; } = TimeSpan.FromMinutes(5);
    public int SchedulingBatchSize { get; set; } = 32;

    internal void Validate()
    {
        if (MaxConcurrentExecutions <= 0) throw new InvalidOperationException("MaxConcurrentExecutions must be positive.");
        if (ExecutionTimeout <= TimeSpan.Zero) throw new InvalidOperationException("ExecutionTimeout must be positive.");
        if (ExecutionLeaseDuration <= TimeSpan.Zero) throw new InvalidOperationException("ExecutionLeaseDuration must be positive.");
        if (SchedulingBatchSize <= 0) throw new InvalidOperationException("SchedulingBatchSize must be positive.");
    }
}
