using System.Collections.ObjectModel;

namespace ArchenaAI.Common.Semantic.Kernel.Context;

/// <summary>Immutable, budget-validated context package supplied to an agent.</summary>
public sealed record ContextPackage
{
    public ContextRequest Request { get; }
    public IReadOnlyList<ContextItem> Items { get; }
    public IReadOnlyList<ContextSelection> Selections { get; }
    public int EstimatedTokens { get; }

    public ContextPackage(ContextRequest request, IEnumerable<ContextItem> items,
        IEnumerable<ContextSelection> selections, int estimatedTokens)
    {
        Request = request ?? throw new ArgumentNullException(nameof(request));
        Items = new ReadOnlyCollection<ContextItem>((items ?? throw new ArgumentNullException(nameof(items))).ToArray());
        Selections = new ReadOnlyCollection<ContextSelection>((selections ?? throw new ArgumentNullException(nameof(selections))).ToArray());
        if (estimatedTokens < 0 || estimatedTokens > request.Budget.AvailableContextTokens)
            throw new ArgumentOutOfRangeException(nameof(estimatedTokens), "Context package exceeds its allocation.");
        if (Items.Count > request.Budget.MaximumItems)
            throw new ArgumentException("Context package exceeds its item limit.", nameof(items));
        EstimatedTokens = estimatedTokens;
    }
}
