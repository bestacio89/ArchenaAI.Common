using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using ArchenaAI.Common.Semantic.Kernel.Tasks;

namespace ArchenaAI.Common.Semantic.Runtime.Execution;

/// <summary>
/// Host adapter that executes a specialist task. Implementations must invoke managed actions
/// exclusively through IActionExecutionGateway; this interface grants no action authority.
/// </summary>
public interface ITaskAgentExecutor
{
    ValueTask<TaskAgentExecutionResult> ExecuteAsync(
        StructuredTaskContract task,
        AgentProfile profile,
        CancellationToken cancellationToken);
}
