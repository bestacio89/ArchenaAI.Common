namespace ArchenaAI.Common.Semantic.Runtime.Context;

/// <summary>Estimates token consumption without binding Kernel contracts to a model provider.</summary>
public interface IContextTokenEstimator
{
    int EstimateTokens(string content);
}
