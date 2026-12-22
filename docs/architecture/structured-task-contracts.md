# Structured Task Contracts

## Purpose
A `StructuredTaskContract` is an immutable, versioned specification of engineering work. It makes intent, ownership, inputs, outputs, dependencies, constraints, risks, acceptance criteria, QA requirements and human decision points explicit.

It describes a task; it is not a workflow state machine, delegation engine or execution grant. Deterministic orchestration and lifecycle transitions belong to a later Runtime checkpoint.

## Required task information
Every contract includes a stable task identifier, positive contract version, correlation identifier, objective, description, responsible specialist role, expected deliverables, acceptance criteria and all mandatory QA lifecycle gates. Optional metadata includes parent task, assigned agent profile, input references, prerequisites, technical/business/operational constraints, identified risks and human authority requirements.

Collections are defensively copied. Identifiers within keyed collections must be unique. A task cannot depend on itself. Inputs are references with media types; arbitrary executable CLR objects are not embedded in the task contract.

## Mandatory QA lifecycle
Every task must define a QA requirement for each gate:
1. Requirements analysis.
2. Risk assessment.
3. Acceptance-criteria review.
4. Test strategy.
5. Verification.
6. Final disposition.

Each gate is mandatory and assigned to the QA Lead role. Task authors cannot remove a gate, downgrade it to optional or replace QA with the implementing role. The contract records the requirement; Runtime workflow enforcement will be implemented in the deterministic orchestration checkpoint.

## Human authority requirements
A task may identify decisions requiring a human authority role: Business/Product Owner, QA Authority, Software Architect, Project Manager, Task Owner or Custom. These declarations identify required decision ownership. They do not represent a decision, approval evidence or identity credential. Approval lifecycle remains governed by A2 and host-provided trusted authority resolution.

## Validation and evolution
The contract rejects missing mandatory text, invalid enum values, non-positive versions, empty deliverable/acceptance/QA collections, duplicate keyed items, self-dependencies and missing QA gates. Changes to task intent or acceptance semantics should produce a new contract version. Correlation identifiers should remain stable across related task activity, while task identifiers identify the logical work item.

## Boundaries
- Kernel contracts are MCP-independent.
- Profiles and task contracts do not grant execution capabilities.
- Runtime remains responsible for authorization, human approval and side-effect execution.
- Workflow state, retries, delegation ordering and deterministic execution remain outside A3.
