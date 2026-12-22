namespace ArchenaAI.Common.Semantic.Runtime.State;

/// <summary>Opaque claim token issued only by an atomic durable-store claim operation.</summary>
public sealed record TaskExecutionLease(
    string TaskId,
    string LeaseId,
    string Owner,
    long SnapshotVersion,
    DateTimeOffset ExpiresAt);
