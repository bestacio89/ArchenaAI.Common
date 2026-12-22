namespace ArchenaAI.Common.Semantic.Kernel.Context;

/// <summary>Hard provider-neutral context allocation limits. Token counts are estimates until a provider tokenizer is supplied.</summary>
public sealed record ContextBudget
{
    public int MaximumTokens { get; }
    public int ReservedInstructionTokens { get; }
    public int ReservedOutputTokens { get; }
    public int MaximumItems { get; }
    public int AvailableContextTokens => MaximumTokens - ReservedInstructionTokens - ReservedOutputTokens;

    public ContextBudget(int maximumTokens, int reservedInstructionTokens, int reservedOutputTokens, int maximumItems)
    {
        if (maximumTokens <= 0) throw new ArgumentOutOfRangeException(nameof(maximumTokens));
        if (reservedInstructionTokens < 0) throw new ArgumentOutOfRangeException(nameof(reservedInstructionTokens));
        if (reservedOutputTokens < 0) throw new ArgumentOutOfRangeException(nameof(reservedOutputTokens));
        if (maximumItems <= 0) throw new ArgumentOutOfRangeException(nameof(maximumItems));
        if ((long)reservedInstructionTokens + reservedOutputTokens >= maximumTokens)
            throw new ArgumentException("Instruction and output reservations must leave a positive context allocation.");
        MaximumTokens = maximumTokens;
        ReservedInstructionTokens = reservedInstructionTokens;
        ReservedOutputTokens = reservedOutputTokens;
        MaximumItems = maximumItems;
    }
}
