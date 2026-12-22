namespace ArchenaAI.Common.Semantic.Runtime.Auditing;

/// <summary>Persists or exports governed action audit events.</summary>
public interface IActionExecutionAuditSink
{
    ValueTask WriteAsync(ActionExecutionAuditRecord record, CancellationToken cancellationToken);
}