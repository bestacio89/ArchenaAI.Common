namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>Internal, action-bound, single-use authorization marker issued by the Semantic Runtime.</summary>
internal sealed class ActionExecutionPermit
{
    private int _consumed;

    internal string ActionName { get; }

    internal ActionExecutionPermit(string actionName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(actionName);
        ActionName = actionName;
    }

    internal bool TryConsume(string actionName) =>
        string.Equals(ActionName, actionName, StringComparison.OrdinalIgnoreCase)
        && Interlocked.CompareExchange(ref _consumed, 1, 0) == 0;
}