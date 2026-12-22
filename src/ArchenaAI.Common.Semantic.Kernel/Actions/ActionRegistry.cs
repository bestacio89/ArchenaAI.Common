using System.Collections.Concurrent;

namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>Stores action implementations and exposes metadata discovery.</summary>
public sealed class ActionRegistry
{
    private readonly ConcurrentDictionary<string, IAction> _actions =
        new(StringComparer.OrdinalIgnoreCase);

    public void Register(IAction action)
    {
        ArgumentNullException.ThrowIfNull(action);
        ArgumentException.ThrowIfNullOrWhiteSpace(action.Name);
        if (!_actions.TryAdd(action.Name, action))
            throw new InvalidOperationException($"An action named '{action.Name}' is already registered.");
    }

    public bool TryGetGovernanceDescriptor(string name, out ActionGovernanceDescriptor? descriptor)
    {
        descriptor = null;
        if (string.IsNullOrWhiteSpace(name)
            || !_actions.TryGetValue(name, out var action)
            || action is not IGovernedAction governedAction)
            return false;

        descriptor = governedAction.Governance;
        return descriptor is not null;
    }

    public IReadOnlyCollection<ActionDescriptor> DescribeAll() =>
        _actions.Values.Select(action => action.Descriptor).ToArray();

    /// <summary>Internal invocation surface available only to the friend Runtime assembly.</summary>
    internal async ValueTask<object?> ExecuteAuthorizedAsync(
        string name,
        IActionContext context,
        ActionExecutionPermit permit,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(permit);
        cancellationToken.ThrowIfCancellationRequested();

        if (!_actions.TryGetValue(name, out var action))
            throw new KeyNotFoundException($"Action '{name}' is not registered.");
        if (action is not IGovernedAction)
            throw new InvalidOperationException($"Action '{name}' has no governance metadata.");

        return await action.ExecuteAsync(context, cancellationToken).ConfigureAwait(false);
    }
}