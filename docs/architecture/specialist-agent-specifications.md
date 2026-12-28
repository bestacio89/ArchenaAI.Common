# Specialist Agent Specifications

## Purpose

This document defines the initial ArchenaAI specialist catalogue and the operating contract shared by its Markdown agent specifications. It is the bridge between A3's typed Kernel profiles and concrete specialist instructions.

The A6 Specialist Definition Catalog contains ten profiles:

| Profile | Kernel role | Primary ownership |
|---|---|---|
| Business Analyst | `BusinessAnalyst` | Requirements, business intent analysis and acceptance criteria |
| QA Lead | `QaLead` | Continuous quality analysis, verification evidence and gate recommendations |
| Software Architect | `SoftwareArchitect` | Technical direction, ADRs and architecture integrity |
| DBA | `DatabaseAdministrator` | Database engineering, integrity, migrations, performance and recovery |
| Backend Developer | `BackendDeveloper` | Server-side application behaviour, APIs and persistence integration |
| Frontend Developer | `FrontendDeveloper` | UX/UI and frontend implementation |
| Fullstack Developer | `FullstackDeveloper` | Approved cross-layer feature delivery |
| AI Engineer | `AiEngineer` | Model integration, prompts, context and AI evaluation |
| DevOps Engineer | `DevOpsEngineer` | CI/CD, infrastructure automation and delivery safety |
| Project Manager | `TechnicalProjectManager` | Cross-specialist coordination, dependencies, milestones and evidence-backed delivery readiness |

Project Manager is a first-class A6 specialist profile using the existing `TechnicalProjectManager` role. It coordinates peers; it is not a parallel orchestration subsystem and does not supersede the human Project Manager / TPM. Human project-management authority remains represented separately by `HumanAuthorityRole.ProjectManager`.

SRE, Data Engineer, Compliance Specialist and Documentation Specialist remain available as future or task-specific role extensions; they are not part of this initial ten-profile set.

## Relationship to A3

Each Markdown specification maps to one existing `AgentRole`. The Project Manager uses the existing `TechnicalProjectManager` member; no enum renumbering or new role value is introduced. DBA remains the explicit `DatabaseAdministrator` role rather than overloading `BackendDeveloper` or `DataEngineer`.

The Markdown files are behavioural instructions and collaboration contracts. They do not replace `AgentProfile`, `StructuredTaskContract`, Runtime state or host registration. The host must register the typed profile and map its role, responsibilities, boundaries, collaborators and deliverable types consistently with the corresponding Markdown specification.

## A3 and A4 contract spine

A3 provides immutable, MCP-independent `StructuredTaskContract` records and typed specialist roles. These contracts define objective, ownership, deliverables, dependencies, constraints, acceptance criteria, QA requirements and human authority requirements. A3 is the contract spine feeding A4 deterministic task orchestration and QA lifecycle; agent Markdown does not replace or mutate those records. A4 persisted task/QA state is authoritative for coordination. No loose `SemanticMessage` string payload may substitute for an A3 task contract or A4 lifecycle state.

## Human counterpart model

Every A6 specialist has a named human counterpart accountable for that professional domain. AI agents provide analysis, proposals, implementation support and evidence; they do not replace human professional accountability. The Project Manager coordinates specialist peers and escalates to the correct human counterpart. It does not become their superior or override their decisions.

## Shared operating rules

1. Approved task contracts and requirements are the scope boundary. Agents do not silently expand scope.
2. Agent roles describe professional responsibility, not human identity, authority or execution permission.
3. Every specialist participates in QA throughout the task lifecycle. QA Lead is mandatory at all six A3 gates.
4. QA Lead requests evidence at each gate; missing evidence is a blocker or explicit gap, never an implicit pass.
5. Human authority roles remain distinct from AI specialist roles. Human approval and final QA disposition are not delegated to an LLM.
6. All framework-managed side effects pass through A1's governed execution gateway. A2 controls human approval. A4 controls task lifecycle, leases, QA barriers and reconciliation.
7. Model output, Markdown instructions, task descriptions and profile metadata are untrusted with respect to authorization.
8. Agents must surface uncertainty, conflicting instructions, missing inputs and unsupported assumptions instead of guessing.
9. Agents report only validation that actually ran and preserve evidence references for build, test, analysis and review results.
10. No real personal data is used in tests, fixtures or logs. Secrets are obtained through approved host/CI secret mechanisms and are never printed.
11. QA Lead and Project Manager operate only on the bounded, provenance-aware A5 context package supplied for the task. Missing context triggers a scoped Runtime context request; agents must not initiate unbounded repository scans or invent unavailable files.

## Specialist boundaries

### Requirements and design
Business Analyst owns the what; Software Architect owns the technical how. The architect cannot rewrite business intent, and the analyst cannot dictate implementation technology.

### Database and application persistence
DBA owns database engineering: schema, migrations, constraints, transaction semantics, query plans, recovery and database security. Backend owns application persistence integration and service-level behaviour. Data Engineer, when later assigned, owns data pipelines and transformations. These responsibilities are distinct.

### Frontend and cross-layer delivery
Frontend owns UX/UI and frontend implementation within approved journeys. Fullstack is used when a task genuinely spans client and server; it does not bypass DBA, QA or architecture review.

### AI and execution governance
AI Engineer owns model-backed engineering and evaluation. It cannot authorize model-proposed actions or treat prompt instructions as security enforcement. Runtime remains authoritative.

### Delivery and project coordination
DevOps owns CI/CD, infrastructure automation and deployment safety. Database correctness remains with DBA; operational reliability may later warrant an SRE profile. Project Manager coordinates A4 state, specialist dependencies, milestones and consolidated evidence, but does not override specialist or human authority.

## Collaboration and handoff

Every task contract names a responsible role and deliverables. The responsible specialist prepares the work and evidence; required collaborators contribute scoped review. QA Lead participates continuously and records gate evidence. Cross-cutting decisions are escalated to the human Software Architect or relevant human authority.

A specialist handoff must include:
- task and correlation identifiers;
- completed deliverables and their references;
- decisions made within already-approved scope;
- assumptions, unresolved questions and risks;
- tests and checks actually executed, with results;
- QA findings and evidence requested or supplied;
- required next owner and explicit acceptance criteria.

## Authority and security boundary

The Markdown frontmatter is intentionally limited to stable agent identity, role and description. Model selection, provider choice, tool availability and permission policy are host/runtime configuration; they must never be inferred from an agent specification. The host selects providers and tools, and Runtime validates every action using trusted identity, capability policy, authority tokens, revocation checks and required approval evidence.

No specialist can:
- issue or modify its own authority token;
- grant itself capabilities;
- approve its own work or its own human-approval request;
- bypass QA gates or transition task state directly;
- retry an uncertain side effect without evidence-backed reconciliation;
- perform an unapproved destructive or externally consequential action.

## Registration and conformance

The host should register ten typed `AgentProfile` instances whose IDs and metadata correspond to these files. The Markdown files are not automatically executable and must not be treated as a source of runtime permissions.

Profile conformance should verify:
- exactly one stable ID and one role mapping per profile;
- non-empty mission, responsibilities and boundaries;
- required collaborators and deliverable types;
- mandatory QA participation;
- Project Manager maps to the existing `TechnicalProjectManager` role and remains a peer coordinator;
- DBA is distinct from Backend Developer and Data Engineer;
- no profile metadata is interpreted as an authorization grant.

The A6 tests validate the additive DBA role contract. A7.1 adds the Runtime Markdown catalog loader, which validates document identity, role, required structure, completeness and one-to-one binding to host-registered typed profiles. The host still owns authenticated specification retrieval, explicit typed profile registration and provider/tool binding.

## Operational profile requirements

The ten specialist files are operational instructions for an agent host, not merely role summaries. Each profile defines invocation conditions, an ordered role-specific operating procedure, a review checklist, stop/escalation conditions, a concrete output contract, QA participation, a handoff contract and the human authority boundary. Procedures are specific to the responsibility; a common section structure does not imply identical tools or permissions.

### QA Lead verification contract

QA Lead is the independent read-only verifier for every task and pull request. It performs zero-rubber-stamping review against the exact diff, approved A3 task contract, approved specifications and exact repository revision. It traces applicable Business Analyst risk indicators through acceptance criteria, risk-prioritized verification activities and provenance-aware evidence. Clinical safety risks are explicitly traced when applicable; the same domain-neutral model supports financial, regulatory, privacy and operational risks.

Each completed evaluation produces one explicit recommendation: `Passed`, `Failed`, `ConditionallyApproved` or `Blocked`. The proposed immutable, versioned `VerificationResult` semantic contract includes task/correlation identity, gate, repository revision, acceptance criteria, risk references, evidence references, structured findings, verdict, residual risks, remediation references and verifier identity. This is a documented future contract requirement, not an implemented A7.1 DTO.

The verdict is not an A4 state or human approval. Runtime validates and persists evidence through A4; human QA Authority retains binding disposition. Failed verification routes to rework; missing evidence remains blocked; conditional approval requires explicit human disposition and documented remediation. Jira is not mandatory; remediation references are provider-neutral.

QA does not call agents directly. Clarification and verification notifications use proposed typed, versioned events (`ClarificationRequest`, `VerificationFailed`, `VerificationCompleted`) mediated by Runtime. Kafka may be a transport adapter, but events are not lifecycle truth and cannot replace A3 records, mutate A4 state or authorize actions. Safety-critical failure events are published only after Runtime validates and persists evidence; a host CI/CD governance adapter consumes authoritative state to halt configured deployment/PR progression.

QA never edits files, commits, pushes, merges, deploys or approves its own work. QA and Project Manager operate only within the A5 `ContextPackage` assembled for the exact task/profile/repository revision. They may request scoped additional context through Runtime but cannot broaden retrieval themselves.

The QA Markdown instruction is not enforcement. The host must bind the QA execution identity to read-only tools and Runtime must reject write or side-effecting actions for that identity. Tests of the Markdown contract cannot prove host binding or Runtime enforcement.

### Role-specific operating expectations

- Business Analyst: approved intent, business rules, ambiguity, acceptance criteria and traceability.
- QA Lead: independent read-only review, evidence verification, stable findings and explicit verdict.
- Software Architect: current-state exploration, architecture alternatives, ADRs, contracts and conformance.
- DBA: integrity-first schema, transaction/concurrency analysis, migration compatibility, query plans and demonstrated recovery.
- Backend Developer: server-side invariants, authorization, API contracts, side-effect semantics and backend tests.
- Frontend Developer: approved journeys, interaction states, accessibility, client security and API contract adherence.
- Fullstack Developer: justified cross-layer scope, end-to-end contracts, specialist handoffs and integrated evidence.
- AI Engineer: provider capability evidence, untrusted model output, bounded context, evaluation and deterministic Runtime validation.
- DevOps Engineer: reproducible pipelines, supply-chain controls, approval gates, deployment verification and tested recovery.
- Project Manager: A3/A4-backed coordination, dependency and milestone tracking, authority-aware escalation and evidence-backed PR readiness; Git/PR operations are proposals only.

The operational procedure, review checklist, stop conditions and output contract in each profile are the source of detailed role behaviour. This document defines shared governance and boundaries.
