using ArchenaAI.Common.Semantic.Kernel.Context;

namespace ArchenaAI.Common.Semantic.Runtime.Context;

/// <summary>Retrieves candidate context for the exact request scope. Implementations must not broaden scope.</summary>
public interface IContextSource
{
    string SourceId { get; }
    ValueTask<IReadOnlyList<ContextItem>> RetrieveAsync(ContextRequest request, CancellationToken cancellationToken);
}
