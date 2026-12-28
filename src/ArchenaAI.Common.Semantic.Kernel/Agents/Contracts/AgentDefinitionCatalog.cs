using System.Collections.ObjectModel;

namespace ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;

/// <summary>Immutable, deterministically ordered catalogue of validated specialist definitions.</summary>
public sealed class AgentDefinitionCatalog : IAgentDefinitionCatalog
{
    private readonly IReadOnlyDictionary<string, AgentDefinition> _definitions;
    private readonly IReadOnlyList<AgentDefinition> _orderedDefinitions;

    public AgentDefinitionCatalog(IEnumerable<AgentDefinition> definitions)
    {
        ArgumentNullException.ThrowIfNull(definitions);

        var indexed = new Dictionary<string, AgentDefinition>(StringComparer.OrdinalIgnoreCase);
        foreach (var definition in definitions)
        {
            ArgumentNullException.ThrowIfNull(definition);
            if (!indexed.TryAdd(definition.Profile.Id, definition))
            {
                throw new InvalidOperationException($"An agent definition with identifier '{definition.Profile.Id}' is duplicated.");
            }
        }

        _definitions = new ReadOnlyDictionary<string, AgentDefinition>(indexed);
        _orderedDefinitions = Array.AsReadOnly(indexed.Values
            .OrderBy(x => x.Profile.Id, StringComparer.OrdinalIgnoreCase)
            .ToArray());
    }

    public IReadOnlyList<AgentDefinition> GetAll() => _orderedDefinitions;

    public bool TryGet(string profileId, out AgentDefinition? definition)
    {
        if (string.IsNullOrWhiteSpace(profileId))
        {
            definition = null;
            return false;
        }

        return _definitions.TryGetValue(profileId, out definition);
    }

    public AgentDefinition GetRequired(string profileId)
    {
        if (string.IsNullOrWhiteSpace(profileId))
        {
            throw new ArgumentException("A profile identifier is required.", nameof(profileId));
        }

        return _definitions.TryGetValue(profileId, out var definition)
            ? definition
            : throw new KeyNotFoundException($"Agent definition '{profileId}' is not registered.");
    }
}
