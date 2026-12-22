using Microsoft.Extensions.Logging;

namespace ArchenaAI.Common.Semantic.Runtime.Auditing;

/// <summary>
/// Operational logging sink. This is not an immutable or regulated audit store;
/// production hosts should replace it with a durable implementation.
/// </summary>
public sealed class LoggingActionExecutionAuditSink : IActionExecutionAuditSink
{
    private readonly ILogger<LoggingActionExecutionAuditSink> _logger;

    public LoggingActionExecutionAuditSink(ILogger<LoggingActionExecutionAuditSink> logger)
    {
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public ValueTask WriteAsync(ActionExecutionAuditRecord record, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _logger.LogInformation(
            "Governed action event {EventName}: action={ActionName}, actor={ActorId}, correlation={CorrelationId}, status={Status}, detail={Detail}",
            record.EventName, record.ActionName, record.ActorId, record.CorrelationId, record.Status, record.Detail);
        return ValueTask.CompletedTask;
    }
}