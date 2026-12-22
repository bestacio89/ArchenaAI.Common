# Task Orchestration Security Model

## Authority separation

- A structured task contract describes requested work; it does not grant capabilities.
- An agent profile describes responsibility; it does not authenticate an agent or grant tool access.
- The host executor is an adapter, not an alternate action gateway.
- All ArchenaAI-managed side effects must pass through the A1 governed execution gateway.
- A task's QA Lead agent cannot issue the binding human QA Authority disposition.

## Fail-closed execution

The Runtime rejects unassigned profiles, missing profiles and role mismatches before invoking the executor. The host must register trusted persistence and executor adapters. No in-memory production store or permissive executor is registered by default.

## Concurrency and replay

Claims and transitions are required to be atomic in the durable store and use expected snapshot versions. Lease identifiers bind subsequent transitions to the claim. A stale version, stale lease or duplicate claim must fail without mutation.

## Uncertain outcomes

A timeout, process loss or exception after invocation does not prove that no side effect occurred. The Runtime records OutcomeUnknown and requires reconciliation. It must not reset such work to Ready or automatically retry it.

## Human QA authority

All six QA gates remain mandatory under the A3 contract. QA Lead evidence is necessary but does not replace the human QA Authority decision required for final disposition. Task-level QA decision evidence is a distinct security contract from A2 action approval evidence.
