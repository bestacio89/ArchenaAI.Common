# Governed Action Execution Architecture

## Purpose

A1 closes the gap between the Kernel action registry and MCP governance. Every action invocation initiated through ArchenaAI framework APIs must pass through a single Semantic Runtime gateway.

The LLM is an untrusted proposer. It can name an action and provide arguments, but it cannot supply trusted actor identity, authority, runtime profile or approval evidence.

## Dependency direction

```text
Semantic Kernel  ─────────┐
                          ├── Semantic Runtime ── MCP Governance
Host identity / audit ────┘
```

- Kernel owns action contracts, descriptors, registry and planner.
- MCP owns capabilities, authority contracts, runtime profiles and policy evaluation.
- Runtime references both and implements the governed execution gateway.
- Kernel must not reference MCP.
- Kernel-only composition registers a deny-only gateway. AddArchenaSemanticRuntime replaces it with the governed implementation; this preserves service-provider compatibility without enabling ungoverned actions.

## Contracts

### Kernel

- IGovernedAction: executable action with explicit ActionGovernanceDescriptor.
- ActionExecutionRequest: proposal data only; no trusted authority fields.
- IActionExecutionGateway: only framework-managed invocation contract.
- ActionExecutionResult: typed status and audit outcome.
- ActionExecutionPermit: internal-construction marker required by the registry.

The registry exposes descriptors for discovery. Its invocation method is internal to the Kernel/Runtime friend-assembly boundary and requires a permit created by the Semantic Runtime after authorization.

### Runtime

- IActionExecutionIdentityResolver: resolves authenticated actor, agent, authority and profile from trusted host state.
- IAuthorityRevocationValidator: validates current revocation status.
- IActionApprovalEvidenceValidator: validates approval evidence when required.
- IActionExecutionAuditSink: records authorization and execution events.
- GovernedActionExecutionGateway: orders checks and performs one invocation.

### MCP

- RuntimeTribunal: checks profile capability allow-list and policy compliance.
- CapabilityAuthorizationEvaluator: mandatory check of authority capability grant and expiration.
- Additional policy evaluators are selected by the runtime profile.

## Execution sequence

1. Validate request and registered action metadata.
2. Resolve trusted execution identity.
3. Verify actor identity matches the authority token's IssuedTo.
4. Verify token issue and expiration timestamps.
5. Validate revocation status.
6. Evaluate profile capability allow-list and mandatory MCP authority policy.
7. Validate approval evidence if either action metadata or the granted capability requires it.
8. Record the authorization event before executing.
9. Invoke the action exactly once.
10. Record the outcome and return a typed result.

Any failed or unresolved security check prevents invocation. If the pre-execution audit write fails, the action is not started. If the final audit write fails after a successful side effect, the result remains successful with AuditRecorded = false; callers must not blindly retry it.

## Composition

The host registers its identity resolver:

```csharp
services.AddArchenaKernel(configuration);
services.AddArchenaSemanticRuntime();
services.AddScoped<IActionExecutionIdentityResolver, HostActionExecutionIdentityResolver>();
```

The Runtime registration provides fail-closed defaults for revocation and approval validation and a structured logging audit sink. The host should replace these with production implementations.

## A1 boundaries

A1 does not implement the human approval request/decision lifecycle (A2), agent profiles and structured task contracts (A3), deterministic multi-agent workflow state machines and cumulative budgets (A4), or engineering context graph and traceability (A5 onward).

The permit protects framework-managed invocation paths. It is not a sandbox against application code that directly invokes an action instance it already owns; host application boundaries and action implementation visibility remain part of the security model.
