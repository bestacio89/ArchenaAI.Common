using System.Text.Json;

namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Describes a tool the model may propose; it does not grant permission to execute it.</summary>
public sealed record ModelToolDefinition
{
    public ModelToolDefinition(string name, string description, JsonElement parametersSchema)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentNullException.ThrowIfNull(description);

        if (parametersSchema.ValueKind != JsonValueKind.Object)
        {
            throw new ArgumentException("Tool parameter schema must be a JSON object.", nameof(parametersSchema));
        }

        Name = name.Trim();
        Description = description;
        ParametersSchema = parametersSchema.Clone();
    }

    public string Name { get; }

    public string Description { get; }

    public JsonElement ParametersSchema { get; }
}
