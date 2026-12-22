# Authoring Governed Actions

All actions intended for invocation through ArchenaAI must implement IGovernedAction.

## Required metadata

Every action declares:
- Stable action ID matching IAction.Name.
- Capability ID required for invocation.
- Origin and target components.
- Origin and target architectural layers.
- One or more responsibility domains.
- Whether human approval is required.
- Risk classification.

Example:

```csharp
public sealed class RepositoryReadAction : IGovernedAction
{
    public string Name => "repository.read";

    public ActionDescriptor Descriptor { get; } = new(
        "repository.read",
        "Read repository metadata",
        new Dictionary<string, string> { ["path"] = "Repository-relative path" });

    public ActionGovernanceDescriptor Governance { get; } = new()
    {
        ActionId = "repository.read",
        CapabilityId = "repo.read",
        OriginComponent = "Agent",
        TargetComponent = "Repository",
        OriginLayer = "Application",
        TargetLayer = "Application",
        ResponsibilityDomains = new HashSet<string>(StringComparer.Ordinal) { "Architecture" },
        RequiresHumanApproval = false,
        RiskClassification = "ReadOnly"
    };

    public Task<object?> ExecuteAsync(IActionContext context, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Task.FromResult<object?>(null);
    }
}
```

The example is a contract illustration; the actual repository operation is application-specific.

## Do not derive authority from action arguments

Never accept actor identity, authority tokens, capability grants, runtime profiles, approval decisions, approval evidence or project security scope from LLM-generated arguments.

The Runtime resolves these values through IActionExecutionIdentityResolver, which the host must implement using authenticated execution context.

## Capability and approval

The action's declared capability must be granted by both the authority token and the selected runtime profile.

Set RequiresHumanApproval when the action itself requires approval. The Runtime also checks the granted capability's CapabilityConstraints.RequiresHumanApproval flag.

For approval-required actions, the host must configure a durable IApprovalRequestStore, a trusted IApprovalAuthorityResolver and AddArchenaHumanApproval. The identity resolver may supply typed ApprovalEvidence only from trusted host state after a human decision. Evidence must not be copied from action arguments.

The default fingerprint provider supports JSON values, strings, booleans, numeric primitives, GUIDs, date/time values, dictionaries and sequences. Unsupported CLR objects are rejected. Normalize complex action arguments into stable JSON values before creating the ActionExecutionRequest, or provide a separately reviewed deterministic fingerprint provider.

## Idempotency and side effects

The gateway does not retry action implementations. Actions that call external systems should define idempotency at the external boundary, honour cancellation where safe, return explicit outcomes, avoid hiding partial completion and emit domain-level audit information where required.

## Registration and composition

Register actions in the Kernel's scoped ActionRegistry. Register the Runtime and host trust adapters:

```csharp
services.AddArchenaKernel(configuration);
services.AddArchenaSemanticRuntime();
services.AddScoped<IActionExecutionIdentityResolver, HostActionExecutionIdentityResolver>();
services.AddScoped<IApprovalRequestStore, DurableApprovalRequestStore>();
services.AddScoped<IApprovalAuthorityResolver, HostApprovalAuthorityResolver>();
services.AddArchenaHumanApproval();
```

The host identity resolver must resolve actor, authority, runtime profile and approval evidence from authenticated state, not from action arguments.
