namespace ArchenaAI.Common.Semantic.Kernel.Actions;

/// <summary>An action that declares mandatory governance metadata.</summary>
public interface IGovernedAction : IAction
{
    ActionGovernanceDescriptor Governance { get; }
}