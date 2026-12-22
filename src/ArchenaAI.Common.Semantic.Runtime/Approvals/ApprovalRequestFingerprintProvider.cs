using System.Collections;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using ArchenaAI.Common.Semantic.Kernel.Actions;
using ArchenaAI.Common.Semantic.Runtime.Identity;

namespace ArchenaAI.Common.Semantic.Runtime.Approvals;

/// <summary>
/// Produces canonical JSON for supported scalar, JSON, dictionary and sequence values.
/// Unknown CLR objects are rejected rather than fingerprinted through unstable reflection serialization.
/// </summary>
public sealed class ApprovalRequestFingerprintProvider : IApprovalRequestFingerprintProvider
{
    public ApprovalRequestFingerprint Create(
        ActionExecutionRequest request,
        ActionGovernanceDescriptor action,
        ActionExecutionIdentity identity)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(action);
        ArgumentNullException.ThrowIfNull(identity);

        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream))
        {
            writer.WriteStartObject();
            writer.WriteString("actionId", action.ActionId);
            writer.WriteString("capabilityId", action.CapabilityId);
            writer.WriteString("actorId", identity.ActorId);
            writer.WriteString("agentId", identity.AgentId);
            writer.WriteString("authorityTokenId", identity.Authority.TokenId);
            writer.WriteString("runtimeProfileName", identity.RuntimeProfile.Name);
            writer.WriteString("originComponent", action.OriginComponent);
            writer.WriteString("targetComponent", action.TargetComponent);
            writer.WriteString("originLayer", action.OriginLayer);
            writer.WriteString("targetLayer", action.TargetLayer);
            writer.WriteString("riskClassification", action.RiskClassification);
            writer.WriteBoolean("requiresHumanApproval", action.RequiresHumanApproval);
            writer.WritePropertyName("responsibilityDomains");
            writer.WriteStartArray();
            foreach (var domain in action.ResponsibilityDomains.OrderBy(domain => domain, StringComparer.Ordinal))
                writer.WriteStringValue(domain);
            writer.WriteEndArray();
            writer.WriteString("correlationId", request.CorrelationId);
            writer.WriteString("input", request.Input);
            writer.WritePropertyName("arguments");
            writer.WriteStartObject();
            foreach (var argument in request.Arguments.OrderBy(pair => pair.Key, StringComparer.Ordinal))
            {
                writer.WritePropertyName(argument.Key);
                WriteValue(writer, argument.Value);
            }
            writer.WriteEndObject();
            writer.WriteEndObject();
        }

        var payload = Encoding.UTF8.GetString(stream.ToArray());
        var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(payload)));
        return new ApprovalRequestFingerprint(hash, payload);
    }

    private static void WriteValue(Utf8JsonWriter writer, object? value)
    {
        switch (value)
        {
            case null:
                writer.WriteNullValue();
                return;
            case string text:
                writer.WriteStringValue(text);
                return;
            case bool boolean:
                writer.WriteBooleanValue(boolean);
                return;
            case byte number:
                writer.WriteNumberValue(number);
                return;
            case sbyte number:
                writer.WriteNumberValue(number);
                return;
            case short number:
                writer.WriteNumberValue(number);
                return;
            case ushort number:
                writer.WriteNumberValue(number);
                return;
            case int number:
                writer.WriteNumberValue(number);
                return;
            case uint number:
                writer.WriteNumberValue(number);
                return;
            case long number:
                writer.WriteNumberValue(number);
                return;
            case ulong number:
                writer.WriteNumberValue(number);
                return;
            case decimal number:
                writer.WriteNumberValue(number);
                return;
            case float number when float.IsFinite(number):
                writer.WriteNumberValue(number);
                return;
            case double number when double.IsFinite(number):
                writer.WriteNumberValue(number);
                return;
            case Guid guid:
                writer.WriteStringValue(guid.ToString("D"));
                return;
            case DateTime dateTime:
                writer.WriteStartObject();
                writer.WriteNumber("$dateTimeTicks", dateTime.Ticks);
                writer.WriteString("$dateTimeKind", dateTime.Kind.ToString());
                writer.WriteEndObject();
                return;
            case DateTimeOffset dateTimeOffset:
                writer.WriteStringValue(dateTimeOffset.ToUniversalTime().ToString("O", CultureInfo.InvariantCulture));
                return;
            case Enum enumValue:
                writer.WriteStringValue(enumValue.ToString());
                return;
            case JsonElement element:
                WriteJsonElement(writer, element);
                return;
            case IReadOnlyDictionary<string, object?> readOnlyDictionary:
                WriteDictionary(writer, readOnlyDictionary);
                return;
            case IDictionary<string, object?> dictionary:
                WriteDictionary(writer, dictionary);
                return;
            case IDictionary dictionary:
                writer.WriteStartObject();
                var entries = new List<KeyValuePair<string, object?>>();
                foreach (DictionaryEntry entry in dictionary)
                {
                    if (entry.Key is not string key)
                        throw new NotSupportedException("Approval argument dictionaries must use string keys.");
                    entries.Add(new KeyValuePair<string, object?>(key, entry.Value));
                }
                foreach (var entry in entries.OrderBy(pair => pair.Key, StringComparer.Ordinal))
                {
                    writer.WritePropertyName(entry.Key);
                    WriteValue(writer, entry.Value);
                }
                writer.WriteEndObject();
                return;
            case IEnumerable sequence:
                writer.WriteStartArray();
                foreach (var item in sequence)
                    WriteValue(writer, item);
                writer.WriteEndArray();
                return;
            default:
                throw new NotSupportedException(
                    $"Argument value type '{value.GetType().FullName}' is not supported by deterministic approval fingerprinting.");
        }
    }

    private static void WriteDictionary(Utf8JsonWriter writer, IEnumerable<KeyValuePair<string, object?>> dictionary)
    {
        writer.WriteStartObject();
        foreach (var pair in dictionary.OrderBy(pair => pair.Key, StringComparer.Ordinal))
        {
            writer.WritePropertyName(pair.Key);
            WriteValue(writer, pair.Value);
        }
        writer.WriteEndObject();
    }

    private static void WriteJsonElement(Utf8JsonWriter writer, JsonElement element)
    {
        switch (element.ValueKind)
        {
            case JsonValueKind.Object:
                writer.WriteStartObject();
                foreach (var property in element.EnumerateObject().OrderBy(property => property.Name, StringComparer.Ordinal))
                {
                    writer.WritePropertyName(property.Name);
                    WriteJsonElement(writer, property.Value);
                }
                writer.WriteEndObject();
                break;
            case JsonValueKind.Array:
                writer.WriteStartArray();
                foreach (var item in element.EnumerateArray())
                    WriteJsonElement(writer, item);
                writer.WriteEndArray();
                break;
            case JsonValueKind.String:
                writer.WriteStringValue(element.GetString());
                break;
            case JsonValueKind.Number:
                writer.WriteRawValue(element.GetRawText(), skipInputValidation: false);
                break;
            case JsonValueKind.True:
                writer.WriteBooleanValue(true);
                break;
            case JsonValueKind.False:
                writer.WriteBooleanValue(false);
                break;
            case JsonValueKind.Null:
            case JsonValueKind.Undefined:
                writer.WriteNullValue();
                break;
            default:
                throw new NotSupportedException($"JSON value kind '{element.ValueKind}' is not supported.");
        }
    }
}
