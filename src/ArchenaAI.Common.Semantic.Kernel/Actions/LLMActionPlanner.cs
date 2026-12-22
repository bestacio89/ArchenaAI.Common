using System.Text.Json;
using System.Text.RegularExpressions;
using ArchenaAI.Common.Semantic.Kernel.Actions;

namespace ArchenaAI.Common.Semantic.Kernel.Planning;

/// <summary>Extracts action proposals and submits them to the governed execution gateway.</summary>
public sealed class LLMActionPlanner
{
    private readonly IActionExecutionGateway _executionGateway;
    private static readonly Regex ActionRegex = new(
        @"<Action name=""(?<name>.*?)"">\s*(?<json>\{.*?\})\s*</Action>",
        RegexOptions.Singleline | RegexOptions.IgnoreCase | RegexOptions.Compiled);

    public LLMActionPlanner(IActionExecutionGateway executionGateway)
    {
        _executionGateway = executionGateway ?? throw new ArgumentNullException(nameof(executionGateway));
    }

    public async Task<string> ProcessAsync(string llmResponse, string correlationId, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(llmResponse);
        ArgumentException.ThrowIfNullOrWhiteSpace(correlationId);
        cancellationToken.ThrowIfCancellationRequested();

        var match = ActionRegex.Match(llmResponse);
        if (!match.Success)
            return llmResponse;

        var actionName = match.Groups["name"].Value;
        Dictionary<string, object?> arguments;
        try
        {
            arguments = JsonSerializer.Deserialize<Dictionary<string, object?>>(match.Groups["json"].Value) ?? [];
        }
        catch (JsonException exception)
        {
            return $"[Action '{actionName}' rejected: invalid arguments ({exception.Message})]";
        }

        var result = await _executionGateway.ExecuteAsync(
            new ActionExecutionRequest
            {
                ActionName = actionName,
                Input = llmResponse,
                Arguments = arguments,
                CorrelationId = correlationId
            },
            cancellationToken).ConfigureAwait(false);

        return result.Succeeded
            ? result.Output?.ToString() ?? string.Empty
            : $"[Action '{actionName}' {result.Status}: {result.ErrorMessage ?? result.ErrorCode ?? "execution rejected"}]";
    }
}