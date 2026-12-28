namespace ArchenaAI.Common.Semantic.Kernel.Agents.Contracts;

/// <summary>Pairs a typed specialist profile with its validated instruction document.</summary>
public sealed class AgentDefinition
{
    public AgentProfile Profile { get; }
    public AgentInstructionDocument Instructions { get; }

    public AgentDefinition(AgentProfile profile, AgentInstructionDocument instructions)
    {
        ArgumentNullException.ThrowIfNull(profile);
        ArgumentNullException.ThrowIfNull(instructions);

        if (!string.Equals(profile.Id, instructions.Id, StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException("The instruction identifier must match the typed profile identifier.", nameof(instructions));
        }

        if (profile.Role != instructions.Role)
        {
            throw new ArgumentException("The instruction role must match the typed profile role.", nameof(instructions));
        }

        Profile = profile;
        Instructions = instructions;
    }
}
