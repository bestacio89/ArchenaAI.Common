# ArchenaAI MCP Governance

The MCP project provides runtime capability and policy contracts used by the Semantic Runtime.

## Core components

- IAuthorityToken and capability grants.
- McpRuntimeProfile capability allow-lists and policy selection.
- IPolicyEvaluator implementations.
- RuntimeTribunal governance evaluation.
- Execution budgets and runtime profiles.

## Mandatory authority evaluation

AEG-SEC-AUTH001 is a mandatory security rule. The tribunal evaluates it for every action after checking the profile capability allow-list, even when a profile omits the rule from EnabledRuleIds.

Exactly one mandatory capability authorization evaluator must be registered. Missing or duplicate evaluators produce a critical non-compliant result and fail closed.

Other policy evaluators remain profile-selected. A profile cannot disable the mandatory authority capability/expiry check.

## Runtime integration

The Semantic Runtime adapts Kernel ActionGovernanceDescriptor metadata to IRuntimeActionDescriptor and invokes the tribunal before action execution. MCP does not depend on Kernel or Semantic Runtime.

Register MCP policies through:

```csharp
services.AddArchenaMcp();
```

In a complete application, prefer AddArchenaSemanticRuntime(), which composes MCP registration with the governed action gateway.

## Important boundaries

- AuthorityToken.Revocable is not a revocation store. The Runtime requires a revocation validator and rejects revocable tokens when only the fail-closed default is configured.
- Capability constraints that require human approval are enforced by the Runtime approval validator.
- MCP policy evaluation is not itself action execution. Only the Runtime gateway may issue the Kernel execution permit.
