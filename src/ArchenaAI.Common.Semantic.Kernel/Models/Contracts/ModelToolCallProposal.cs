using System.Text.Json;

namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Untrusted tool-call proposal returned by a model provider.</summary>
public sealed record ModelToolCallProposal
{
    public ModelToolCallProposal(string callId, string name, JsonElement arguments)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(callId);
        ArgumentException.ThrowIfNullOrWhiteSpace(name);

        if (arguments.ValueKind != JsonValueKind.Object)
        {
            throw new ArgumentException("Tool arguments must be a JSON object.", nameof(arguments));
        }

        CallId = callId;
        Name = name;
        Arguments = arguments.Clone();
    }

    public string CallId { get; }

    public string Name { get; }

    public JsonElement Arguments { get; }
}
