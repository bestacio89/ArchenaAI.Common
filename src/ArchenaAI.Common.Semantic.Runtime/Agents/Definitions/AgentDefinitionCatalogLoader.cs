using ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;
using System.Text.RegularExpressions;

namespace ArchenaAI.Common.Semantic.Runtime.Agents.Definitions;

/// <summary>Loads strict, provider-neutral Markdown definitions and binds them to host-registered typed profiles.</summary>
public sealed class AgentDefinitionCatalogLoader
{
    private static readonly string[] RequiredSections =
    [
        "# ", "## Invocation", "## Mandate and ownership", "## You never do",
        "## Inputs", "## Operating procedure", "## Review checklist",
        "## Stop conditions and escalation", "## Output contract",
        "## QA participation", "## Collaboration and handoff",
        "## Human authority boundary", "## Human counterpart and accountability", "## Completion criteria"
    ];

    private readonly AgentDefinitionCatalogOptions _options;

    public AgentDefinitionCatalogLoader(AgentDefinitionCatalogOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        _options = options;
    }

    public async ValueTask<IAgentDefinitionCatalog> LoadAsync(
        IEnumerable<AgentProfile> profiles,
        IAgentSpecificationSource source,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(profiles);
        ArgumentNullException.ThrowIfNull(source);

        var profileMap = new Dictionary<string, AgentProfile>(StringComparer.OrdinalIgnoreCase);
        foreach (var profile in profiles)
        {
            ArgumentNullException.ThrowIfNull(profile);
            if (!profileMap.TryAdd(profile.Id, profile))
            {
                throw new InvalidOperationException($"Typed profile '{profile.Id}' is duplicated.");
            }
        }

        cancellationToken.ThrowIfCancellationRequested();
        var sourceDocuments = await source.LoadAsync(cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(sourceDocuments);

        if (sourceDocuments.Any(document => document is null))
        {
            throw new InvalidOperationException("The specification source returned a null document.");
        }

        var orderedDocuments = sourceDocuments.OrderBy(x => x.SourceId, StringComparer.Ordinal).ToArray();
        var sourceIds = new HashSet<string>(StringComparer.Ordinal);
        foreach (var document in orderedDocuments)
        {
            if (string.IsNullOrWhiteSpace(document.SourceId) || !sourceIds.Add(document.SourceId))
            {
                throw new InvalidOperationException("Specification source identifiers must be non-empty and unique.");
            }
        }

        var definitions = new List<AgentDefinition>(orderedDocuments.Length);
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var sourceDocument in orderedDocuments)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ArgumentNullException.ThrowIfNull(sourceDocument);
            var parsed = Parse(sourceDocument);
            if (!seen.Add(parsed.Id))
            {
                throw new InvalidOperationException($"Specialist instruction '{parsed.Id}' is duplicated.");
            }

            if (!profileMap.TryGetValue(parsed.Id, out var profile))
            {
                throw new InvalidOperationException($"No typed AgentProfile is registered for instruction '{parsed.Id}'.");
            }

            if (profile.Role != parsed.Role)
            {
                throw new InvalidOperationException($"Instruction role '{parsed.Role}' does not match typed profile role '{profile.Role}' for '{parsed.Id}'.");
            }

            definitions.Add(new AgentDefinition(profile, new AgentInstructionDocument(
                parsed.Id, parsed.Description, parsed.Role, parsed.Content)));
        }

        if (_options.RequireCompleteSpecialistCatalogue)
        {
            foreach (var requiredId in _options.RequiredProfileIds)
            {
                if (!seen.Contains(requiredId) || !profileMap.ContainsKey(requiredId))
                {
                    throw new InvalidOperationException($"Required specialist '{requiredId}' is missing its typed profile or instruction document.");
                }
            }

            if (seen.Count != _options.RequiredProfileIds.Count || profileMap.Count != _options.RequiredProfileIds.Count)
            {
                throw new InvalidOperationException("The complete specialist catalogue must contain exactly the configured required profiles and instruction documents.");
            }
        }

        if (seen.Count != profileMap.Count || profileMap.Keys.Any(id => !seen.Contains(id)))
        {
            throw new InvalidOperationException("Every registered typed profile must have exactly one instruction document, and every instruction must have a typed profile.");
        }

        return new AgentDefinitionCatalog(definitions);
    }

    private ParsedDocument Parse(AgentSpecificationSourceDocument source)
    {
        if (string.IsNullOrWhiteSpace(source.SourceId))
        {
            throw new ArgumentException("A specification source identifier is required.", nameof(source));
        }

        if (string.IsNullOrWhiteSpace(source.Content))
        {
            throw new ArgumentException($"Specification '{source.SourceId}' is empty.", nameof(source));
        }

        var content = source.Content.Replace("\r\n", "\n", StringComparison.Ordinal);
        var lines = content.Split('\n');
        if (lines.Length < 5 || lines[0] != "---")
        {
            throw new FormatException($"Specification '{source.SourceId}' must begin with bounded YAML frontmatter.");
        }

        var closingIndex = Array.IndexOf(lines, "---", 1);
        if (closingIndex < 0)
        {
            throw new FormatException($"Specification '{source.SourceId}' has unterminated frontmatter.");
        }

        var metadata = new Dictionary<string, string>(StringComparer.Ordinal);
        for (var index = 1; index < closingIndex; index++)
        {
            var line = lines[index];
            var separator = line.IndexOf(':');
            if (separator <= 0)
            {
                throw new FormatException($"Specification '{source.SourceId}' contains invalid frontmatter at line {index + 1}.");
            }

            var key = line[..separator].Trim();
            var value = line[(separator + 1)..].Trim();
            if (key is not ("name" or "description" or "role") || value.Length == 0 || !metadata.TryAdd(key, value))
            {
                throw new FormatException($"Specification '{source.SourceId}' contains an unsupported, empty or duplicate frontmatter field '{key}'.");
            }
        }

        if (metadata.Count != 3 || !metadata.TryGetValue("name", out var id) ||
            !metadata.TryGetValue("description", out var description) ||
            !metadata.TryGetValue("role", out var roleText))
        {
            throw new FormatException($"Specification '{source.SourceId}' must declare exactly name, description and role.");
        }

        if (!Regex.IsMatch(id, "^[a-z0-9]+(?:-[a-z0-9]+)*$", RegexOptions.CultureInvariant))
        {
            throw new FormatException($"Specification '{source.SourceId}' has an invalid stable name '{id}'.");
        }

        if (!Enum.TryParse<AgentRole>(roleText, ignoreCase: false, out var role) || !Enum.IsDefined(role))
        {
            throw new FormatException($"Specification '{source.SourceId}' declares unknown AgentRole '{roleText}'.");
        }

        var body = string.Join("\n", lines.Skip(closingIndex + 1)).Trim();
        if (body.Length == 0)
        {
            throw new FormatException($"Specification '{source.SourceId}' has no instruction body.");
        }

        if (_options.ValidateInstructionStructure)
        {
            foreach (var section in RequiredSections)
            {
                if (!body.Contains(section, StringComparison.Ordinal))
                {
                    throw new FormatException($"Specification '{source.SourceId}' is missing required section '{section}'.");
                }
            }

            if (role is AgentRole.QaLead or AgentRole.TechnicalProjectManager &&
                !body.Contains("## Bounded context requirement", StringComparison.Ordinal))
            {
                throw new FormatException($"Specification '{source.SourceId}' must declare bounded A5 context requirements for role '{role}'.");
            }
        }

        return new ParsedDocument(id, description, role, body);
    }

    private sealed record ParsedDocument(string Id, string Description, AgentRole Role, string Content);
}
