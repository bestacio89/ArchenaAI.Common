using System.Security.Cryptography;
using System.Text;
using ArchenaAI.Common.Semantic.Kernel.Context;

namespace ArchenaAI.Common.Semantic.Runtime.Context;

/// <summary>Builds deterministic, isolated and budget-bounded context packages from registered sources.</summary>
public sealed class ContextAssemblyService
{
    private readonly IReadOnlyList<IContextSource> _sources;
    private readonly IContextTokenEstimator _tokenEstimator;

    public ContextAssemblyService(IEnumerable<IContextSource> sources, IContextTokenEstimator tokenEstimator)
    {
        ArgumentNullException.ThrowIfNull(sources);
        _tokenEstimator = tokenEstimator ?? throw new ArgumentNullException(nameof(tokenEstimator));
        var materialized = sources.ToArray();
        if (materialized.Any(source => source is null)) throw new ArgumentException("Context sources cannot contain null entries.", nameof(sources));
        if (materialized.Any(source => string.IsNullOrWhiteSpace(source.SourceId)))
            throw new ArgumentException("Every context source must have a stable identifier.", nameof(sources));
        if (materialized.Select(source => source.SourceId).Distinct(StringComparer.Ordinal).Count() != materialized.Length)
            throw new ArgumentException("Context source identifiers must be unique.", nameof(sources));
        _sources = materialized.OrderBy(source => source.SourceId, StringComparer.Ordinal).ToArray();
    }

    public async ValueTask<ContextPackage> AssembleAsync(ContextRequest request, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();

        var candidates = new List<ContextItem>();
        foreach (var source in _sources)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var items = await source.RetrieveAsync(request, cancellationToken).ConfigureAwait(false)
                ?? throw new InvalidOperationException($"Context source '{source.SourceId}' returned null.");
            foreach (var item in items)
            {
                if (item is null) throw new InvalidOperationException($"Context source '{source.SourceId}' returned a null item.");
                if (!string.Equals(item.SourceId, source.SourceId, StringComparison.Ordinal))
                    throw new InvalidOperationException($"Context source '{source.SourceId}' returned an item attributed to another source.");
                ValidateScope(request, item);
                candidates.Add(item);
            }
        }

        var selections = new List<ContextSelection>();
        var selected = new List<ContextItem>();
        var seenContent = new HashSet<string>(StringComparer.Ordinal);
        var usedTokens = 0;
        var ordered = candidates.OrderByDescending(item => item.IsMandatory)
            .ThenByDescending(item => item.Priority)
            .ThenBy(item => item.SourceId, StringComparer.Ordinal)
            .ThenBy(item => item.Id, StringComparer.Ordinal);

        foreach (var item in ordered)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(NormalizeContent(item.Content))));
            if (!seenContent.Add(hash))
            {
                selections.Add(new ContextSelection(item.Id, false, "DuplicateContent", 0));
                continue;
            }

            var estimatedTokens = _tokenEstimator.EstimateTokens(item.Content);
            if (estimatedTokens < 0) throw new InvalidOperationException("Token estimators cannot return negative values.");
            var exceedsItems = selected.Count >= request.Budget.MaximumItems;
            var exceedsTokens = estimatedTokens > request.Budget.AvailableContextTokens - usedTokens;
            if (exceedsItems || exceedsTokens)
            {
                if (item.IsMandatory)
                    throw new InvalidOperationException($"Mandatory context item '{item.Id}' exceeds the available context budget.");
                selections.Add(new ContextSelection(item.Id, false, exceedsItems ? "ItemLimitExceeded" : "TokenBudgetExceeded", estimatedTokens));
                continue;
            }

            selected.Add(item);
            usedTokens = checked(usedTokens + estimatedTokens);
            selections.Add(new ContextSelection(item.Id, true, "Selected", estimatedTokens));
        }

        return new ContextPackage(request, selected, selections, usedTokens);
    }

    private static void ValidateScope(ContextRequest request, ContextItem item)
    {
        if (!string.Equals(request.ProjectId, item.ProjectId, StringComparison.Ordinal) ||
            !string.Equals(request.RepositoryId, item.RepositoryId, StringComparison.Ordinal) ||
            !string.Equals(request.TaskId, item.TaskId, StringComparison.Ordinal) ||
            !string.Equals(request.AgentProfileId, item.AgentProfileId, StringComparison.Ordinal) ||
            !string.Equals(request.SourceRevision, item.SourceRevision, StringComparison.Ordinal))
            throw new InvalidOperationException($"Context item '{item.Id}' violates the requested project, repository, task, agent or revision scope.");
    }

    private static string NormalizeContent(string content) =>
        string.Join(' ', content.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
}
