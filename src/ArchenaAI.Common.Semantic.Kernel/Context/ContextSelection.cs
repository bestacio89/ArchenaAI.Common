namespace ArchenaAI.Common.Semantic.Kernel.Context;

/// <summary>Deterministic inclusion or exclusion decision for one retrieved context item.</summary>
public sealed record ContextSelection(string ItemId, bool Included, string Reason, int EstimatedTokens);
