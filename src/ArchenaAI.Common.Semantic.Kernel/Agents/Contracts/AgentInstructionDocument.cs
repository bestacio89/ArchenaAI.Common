using System.Security.Cryptography;
using System.Text;
using ArchenaAI.Common.Semantic.Kernel.Tasks;

namespace ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;

/// <summary>Validated, immutable instruction content associated with a typed specialist role.</summary>
public sealed class AgentInstructionDocument
{
    public string Id { get; }
    public string Description { get; }
    public AgentRole Role { get; }
    public string Content { get; }
    public string ContentFingerprint { get; }

    public AgentInstructionDocument(string id, string description, AgentRole role, string content)
    {
        Id = ContractValidation.RequiredIdentifier(id, nameof(id));
        Description = ContractValidation.RequiredText(description, nameof(description));
        if (!Enum.IsDefined(role))
        {
            throw new ArgumentOutOfRangeException(nameof(role), role, "The agent role is not defined.");
        }

        Role = role;
        Content = ContractValidation.RequiredText(content, nameof(content));
        ContentFingerprint = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(Content))).ToLowerInvariant();
    }
}
