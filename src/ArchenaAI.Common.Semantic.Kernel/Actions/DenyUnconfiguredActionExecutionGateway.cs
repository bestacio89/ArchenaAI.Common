namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>
/// Safe Kernel-only fallback. It allows service composition without MCP Runtime,
/// but never invokes an action.
/// </summary>
public sealed class DenyUnconfiguredActionExecutionGateway : IActionExecutionGateway
{
    public ValueTask<ActionExecutionResult> ExecuteAsync(
        ActionExecutionRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();

        return ValueTask.FromResult(new ActionExecutionResult
        {
            Status = ActionExecutionStatus.Denied,
            ActionName = request.ActionName,
            CorrelationId = request.CorrelationId,
            ErrorCode = "GOVERNED_RUNTIME_NOT_CONFIGURED",
            ErrorMessage = "Action execution is disabled because the governed Semantic Runtime has not been registered."
        });
    }
}