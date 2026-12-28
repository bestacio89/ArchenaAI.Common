namespace ArchenaAI.Common.Semantic.Kernel.Models.Contracts;

/// <summary>Canonical provider identifier rules shared by model targets and Runtime registration.</summary>
public static class ModelProviderIdentifier
{
    public static string Normalize(string providerId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(providerId);

        var normalized = providerId.Trim().ToLowerInvariant();
        if (normalized.Length > 64 ||
            normalized.Any(character =>
                !(character is >= 'a' and <= 'z' or >= '0' and <= '9' or '.' or '-' or '_')) ||
            normalized[0] is '.' or '-' or '_')
        {
            throw new ArgumentException("Provider identifiers must use a stable lowercase alphanumeric, dot, dash or underscore format.", nameof(providerId));
        }

        return normalized;
    }
}
