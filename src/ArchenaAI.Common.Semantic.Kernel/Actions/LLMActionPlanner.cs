using ArchenaAI.Common.Semantic.Kernel.Actions;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace ArchenaAI.Common.Semantic.Kernel.Planning;

/// <summary>
/// Extracts proposed action calls from LLM output and dispatches them through the action registry.
/// </summary>
public sealed class LLMActionPlanner
{
    private readonly ActionRegistry _actions;

    private static readonly Regex ActionRegex = new(
        @"<Action name=""(?<name>.*?)"">\s*(?<json>\{.*?\})\s*</Action>",
        RegexOptions.Singleline | RegexOptions.IgnoreCase | RegexOptions.Compiled);

    public LLMActionPlanner(ActionRegistry actions)
    {
        _actions = actions ?? throw new ArgumentNullException(nameof(actions));
    }

    public async Task<string> ProcessAsync(
        string llmResponse,
        string correlationId,
        CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(llmResponse);
        ArgumentException.ThrowIfNullOrWhiteSpace(correlationId);
        ct.ThrowIfCancellationRequested();

        var match = ActionRegex.Match(llmResponse);
        if (!match.Success)
        {
            return llmResponse;
        }

        var name = match.Groups["name"].Value;
        var json = match.Groups["json"].Value;
        var args = JsonSerializer.Deserialize<Dictionary<string, object?>>(json) ?? new();

        var context = new ActionContext(
            input: llmResponse,
            args,
            caller: "llm",
            correlationId);

        if (!_actions.TryGet(name, out var action) || action is null)
        {
            return $"[Action '{name}' not found]";
        }

        var result = await action.ExecuteAsync(context, ct).ConfigureAwait(false);
        return result?.ToString() ?? string.Empty;
    }
}
