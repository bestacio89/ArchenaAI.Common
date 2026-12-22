using ArchenaAI.Common.MCP.Abstractions;
using ArchenaAI.Common.MCP.Models;
using ArchenaAI.Common.Semantic.Kernel.Actions;

namespace ArchenaAI.Common.Semantic.Runtime.Execution;

/// <summary>Adapts Kernel action metadata to the MCP tribunal contract.</summary>
internal sealed class RuntimeActionDescriptor : IRuntimeActionDescriptor
{
    public string ActionId { get; }
    public string OriginComponent { get; }
    public string TargetComponent { get; }
    public string OriginLayer { get; }
    public string TargetLayer { get; }
    public string CapabilityId { get; }
    public IReadOnlySet<string> ResponsibilityDomains { get; }
    public RuntimeExecutionContext Context { get; }

    public RuntimeActionDescriptor(ActionGovernanceDescriptor descriptor, RuntimeExecutionContext context)
    {
        ActionId = descriptor.ActionId;
        OriginComponent = descriptor.OriginComponent;
        TargetComponent = descriptor.TargetComponent;
        OriginLayer = descriptor.OriginLayer;
        TargetLayer = descriptor.TargetLayer;
        CapabilityId = descriptor.CapabilityId;
        ResponsibilityDomains = descriptor.ResponsibilityDomains;
        Context = context;
    }
}