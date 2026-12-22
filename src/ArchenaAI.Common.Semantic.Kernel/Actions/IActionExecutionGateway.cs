namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>The sole ArchenaAI-managed entry point for invoking registered actions.</summary>
public interface IActionExecutionGateway
{
    ValueTask<ActionExecutionResult> ExecuteAsync(
        ActionExecutionRequest request,
        CancellationToken cancellationToken);
}