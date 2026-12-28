namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Immutable text message in a provider-neutral model conversation.</summary>
public sealed record ModelMessage
{
    public ModelMessage(ModelMessageRole role, string content, string? toolCallId = null)
    {
        if (!Enum.IsDefined(role))
        {
            throw new ArgumentOutOfRangeException(nameof(role));
        }

        ArgumentNullException.ThrowIfNull(content);

        if (role == ModelMessageRole.Tool)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(toolCallId);
        }
        else if (toolCallId is not null)
        {
            throw new ArgumentException("Only tool-result messages may specify a tool call identifier.", nameof(toolCallId));
        }

        Role = role;
        Content = content;
        ToolCallId = toolCallId;
    }

    public ModelMessageRole Role { get; }

    public string Content { get; }

    public string? ToolCallId { get; }
}
