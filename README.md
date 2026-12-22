# ArchenaAI.Common

A modular .NET 10 foundation for semantic execution, governed tool invocation, agent orchestration, memory and MCP policy enforcement.

ArchenaAI is designed around deterministic execution boundaries: language models may propose work, but framework-managed side effects are performed only by registered capabilities under an explicit runtime authority.

## Modules

| Project | Responsibility |
|---|---|
| ArchenaAI.Common.Semantic.Kernel | Skills, pipelines, action contracts, action metadata, memory integration and LLM connectors |
| ArchenaAI.Common.Semantic.Runtime | Trusted execution identity, governed action gateway, audit integration and runtime coordination |
| ArchenaAI.Common.MCP | Runtime profiles, capabilities, authority contracts, policy evaluators and tribunal |

The Runtime project integrates Kernel and MCP. Kernel does not reference MCP, keeping semantic contracts independent from the governance implementation. Kernel-only composition registers a deny-only action gateway; actions remain disabled until AddArchenaSemanticRuntime replaces that fallback with the governed gateway.

## Governed action execution

Every ArchenaAI-managed action invocation must pass through IActionExecutionGateway. The LLM planner only parses a proposal; it does not resolve or invoke an action directly.

The gateway requires:
- An action registered as IGovernedAction with complete capability and architectural metadata.
- A trusted host-provided IActionExecutionIdentityResolver.
- A current authority token issued to the resolved actor.
- A runtime profile that allows the requested capability.
- The mandatory MCP capability authorization evaluator.
- Revocation validation for revocable authority tokens.
- Valid human approval evidence when action metadata or capability constraints require it.
- A successful pre-execution audit write.

Unconfigured or unresolved security dependencies fail closed. The default revocation validator rejects revocable tokens until a host supplies a revocation store. The default approval validator rejects approval-required actions until the A2 approval lifecycle is implemented and registered.

The default logging audit sink is operational telemetry, not an immutable or regulated audit store. Production hosts should replace it with a durable implementation.

## Composition

```csharp
services.AddArchenaKernel(configuration);
services.AddArchenaSemanticRuntime();
services.AddScoped<IActionExecutionIdentityResolver, HostActionExecutionIdentityResolver>();
```

The identity resolver is a host responsibility. It must use authenticated request or agent execution state and must never trust actor identifiers, authority tokens, runtime profiles or approval decisions supplied by LLM output.

## Documentation

- [Governed action execution architecture](docs/architecture/governed-action-execution.md)
- [Action execution security model](docs/security/action-execution-governance.md)
- [Authoring governed actions](docs/development/action-authoring.md)
- [Semantic Kernel documentation](src/ArchenaAI.Common.Semantic.Kernel/README.md)
- [Semantic Runtime documentation](src/ArchenaAI.Common.Semantic.Runtime/README.md)
- [MCP governance documentation](src/ArchenaAI.Common.MCP/README.md)

## Engineering standards

- .NET 10 and C# 14.
- Nullable reference types and deterministic builds.
- Central Package Management.
- xUnit and FluentAssertions.
- Fail-closed authorization and explicit cancellation propagation.
- One invocation per authorized execution request; no implicit retry after an ambiguous side effect.

## Status

The repository contains active Kernel, Runtime and MCP projects. Runtime orchestration is being implemented incrementally; a project existing in the solution does not imply that every planned runtime capability is complete.

## License

MIT.
