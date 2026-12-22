using System.Collections.Concurrent;
using System.Collections.Frozen;

namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>Stores action implementations and exposes immutable governance metadata discovery.</summary>
public sealed class ActionRegistry
{
    private readonly ConcurrentDictionary<string, IAction> _actions =
        new(StringComparer.OrdinalIgnoreCase);
    private readonly ConcurrentDictionary<string, ActionGovernanceDescriptor> _governanceDescriptors =
        new(StringComparer.OrdinalIgnoreCase);

    public void Register(IAction action)
    {
        ArgumentNullException.ThrowIfNull(action);
        ArgumentException.ThrowIfNullOrWhiteSpace(action.Name);

        ActionGovernanceDescriptor? governanceSnapshot = null;
        if (action is IGovernedAction governedAction)
        {
            var descriptor = governedAction.Governance
                ?? throw new ArgumentException("Governed actions must provide governance metadata.", nameof(action));

            if (!IsValidGovernanceDescriptor(descriptor, action.Name))
                throw new ArgumentException(
                    $"Action '{action.Name}' has incomplete or inconsistent governance metadata.",
                    nameof(action));

            governanceSnapshot = descriptor with
            {
                ResponsibilityDomains = descriptor.ResponsibilityDomains.ToFrozenSet(StringComparer.Ordinal)
            };
        }

        if (!_actions.TryAdd(action.Name, action))
            throw new InvalidOperationException($"An action named '{action.Name}' is already registered.");

        if (governanceSnapshot is not null
            && !_governanceDescriptors.TryAdd(action.Name, governanceSnapshot))
        {
            _actions.TryRemove(action.Name, out _);
            throw new InvalidOperationException(
                $"Governance metadata for action '{action.Name}' could not be registered atomically.");
        }
    }

    public bool TryGetGovernanceDescriptor(string name, out ActionGovernanceDescriptor? descriptor)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            descriptor = null;
            return false;
        }

        return _governanceDescriptors.TryGetValue(name, out descriptor);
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

        if (!permit.TryConsume(name))
            throw new InvalidOperationException("The execution permit is invalid, mismatched or already consumed.");

        if (!_actions.TryGetValue(name, out var action)
            || !_governanceDescriptors.ContainsKey(name))
            throw new KeyNotFoundException($"Governed action '{name}' is not registered.");

        return await action.ExecuteAsync(context, cancellationToken).ConfigureAwait(false);
    }

    private static bool IsValidGovernanceDescriptor(
        ActionGovernanceDescriptor descriptor,
        string actionName) =>
        string.Equals(descriptor.ActionId, actionName, StringComparison.OrdinalIgnoreCase)
        && !string.IsNullOrWhiteSpace(descriptor.CapabilityId)
        && !string.IsNullOrWhiteSpace(descriptor.OriginComponent)
        && !string.IsNullOrWhiteSpace(descriptor.TargetComponent)
        && !string.IsNullOrWhiteSpace(descriptor.OriginLayer)
        && !string.IsNullOrWhiteSpace(descriptor.TargetLayer)
        && !string.IsNullOrWhiteSpace(descriptor.RiskClassification)
        && !string.Equals(descriptor.RiskClassification, "Unclassified", StringComparison.OrdinalIgnoreCase)
        && descriptor.ResponsibilityDomains is { Count: > 0 }
        && descriptor.ResponsibilityDomains.All(domain => !string.IsNullOrWhiteSpace(domain));
}