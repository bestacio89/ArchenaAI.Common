# QA Verification Governance

## Status and scope

This document records the QA Lead operating contract and the intended integration boundaries for independent verification in ArchenaAI. The specialist behaviour is specified in `agents/qa-lead.md`. This document does not claim that the proposed verification DTO, event publisher, Kafka adapter or CI/CD governance adapter has already been implemented.

## Governance position

QA is an independent verification boundary across the complete A3/A4 lifecycle, not a final rubber-stamp step. The QA Lead participates in all six mandatory gates:

1. RequirementsAnalysis
2. RiskAssessment
3. AcceptanceCriteriaReview
4. TestStrategy
5. Verification
6. FinalDisposition

The agent inspects the exact implementation and evidence revision, challenges upstream assumptions, and produces a structured recommendation. The human QA Authority retains binding disposition. Runtime and A4 own state transitions; A2 remains the request-bound human approval lifecycle.

## Risk-to-verification traceability

Every applicable Business Analyst risk indicator must be traceable to requirements, acceptance criteria, verification activities and evidence. The trace chain is:

`Risk reference -> Requirement / acceptance criterion -> Verification case -> Expected bound -> Actual result -> Evidence reference -> Residual risk / disposition`

Clinical safety indicators receive explicit traceability when the product is clinical. The framework remains domain-neutral: financial integrity, privacy, regulatory compliance, data integrity and operational safety risks use the same traceability discipline without being relabelled as clinical risks.

QA consumes approved risk references; it does not rewrite the Business Analyst risk register or invent risk severity. Missing, contradictory or ambiguous risk definitions produce a clarification request through Runtime.

## Typed verification result — proposed contract

The intended `VerificationResult` is an immutable, versioned Kernel contract, not an arbitrary message string. Its minimum semantic fields are:

| Field | Required meaning |
|---|---|
| VerificationId / SchemaVersion | Stable identity and contract version |
| TaskId / TaskVersion / CorrelationId | Exact A3 task traceability |
| AgentProfileId / Gate | Verifier identity and lifecycle gate |
| RepositoryRevision / DiffIdentity | Exact source revision and reviewed change |
| AcceptanceCriteria | Criteria evaluated |
| RiskReferences | Business Analyst risk identifiers and traceability |
| EvidenceReferences | Provenance-aware test, scan, review and CI evidence |
| Findings | Stable IDs, severity, location, proof, impact and remediation |
| Verdict | Passed, Failed, ConditionallyApproved or Blocked |
| ResidualRisks / RemediationReferences | Outstanding risk and provider-neutral remediation |
| VerifiedAt / VerifierIdentity | Timestamp and accountable execution identity |

This is a design requirement for a later bounded implementation checkpoint. It is not part of A7.1's current runtime API. A future implementation must decide canonical serialization, immutable DTO shape, schema evolution, validation, persistence and compatibility tests before introducing the public contract.

## Explicit verdict semantics

| Verdict | QA meaning | Governance consequence |
|---|---|---|
| Passed | All applicable acceptance criteria and safety bounds have current evidence for the exact revision | Eligible for the existing human QA Authority disposition; not an approval or PR merge |
| Failed | A substantive requirement, safety, security, architecture or correctness failure is demonstrated | A4 routes work to rework; progression through the failed gate is blocked |
| ConditionallyApproved | Only explicitly permitted non-blocking deviations remain, with documented owner and remediation reference | Requires explicit human QA Authority disposition; cannot waive mandatory gates |
| Blocked | Verification cannot be completed reliably due to missing dependency, requirement, baseline, environment or evidence | Remains gated until missing inputs are resolved |

These verdicts are QA assessment values, not A4 lifecycle states. Runtime validates and persists the record and uses existing A4 transitions. A4 remains the only authoritative task/QA lifecycle. No verdict may bypass A2 approval where required.

A remediation reference is provider-neutral. Jira is not mandatory; a host may map references to GitHub Issues, Azure DevOps, GitLab or another approved tracker.

## Asynchronous collaboration and typed events

QA does not call other agents directly. It submits typed clarification requests and verification evidence through Runtime. A future event integration may define versioned event contracts such as:

- `ClarificationRequest`: task and correlation identity, ambiguous requirement/risk reference, missing context/evidence, requested clarification and intended authority/recipient.
- `VerificationFailed`: task identity, verification ID, exact repository revision, safety-critical finding references and persisted evidence reference.
- `VerificationCompleted`: verification identity, exact revision, verdict and durable evidence reference.
- `ExecutionResult`: a separate worker-plane result/evidence event, with task and assignment identity, worker identity, execution status, source revision, correlation identity and evidence references. This proposed event is not a QA verdict and cannot transition A4 directly.

These are proposed contracts for a later integration checkpoint. Do not reintroduce loose `SemanticMessage` polymorphism or arbitrary string payloads as substitutes for A3 task contracts or typed verification records. Kafka, if selected/configured as the transport, carries typed, versioned event payloads; it does not own task state, approval or authorization.

Runtime validates and persists evidence before publishing events. For the future execution plane, worker results may return as typed `ExecutionResult` events through the event adapter; they are untrusted transport input until Runtime validates worker identity, assignment binding, correlation, revision and evidence before persisting the outcome through A4. A worker result never returns through A1, and the event bus cannot invoke or authorize an action. Event consumers resolve authoritative A4 state and evidence. Delivery may be duplicated or reordered; consumers must be idempotent and reject stale revisions. The event bus is notification/transport infrastructure, not a second lifecycle store.

## Safety-critical failure and CI/CD governance

For a verified failure on an approved safety-critical boundary:

1. QA submits a typed `VerificationFailed` event proposal bound to the task, verification record, exact repository revision and evidence.
2. Runtime validates it against persisted verification evidence and current A4 state.
3. A configured host event adapter publishes the validated event.
4. A host CI/CD governance adapter consumes the event and authoritative state, halts deployment/promotion and blocks the configured PR workflow step.
5. Runtime routes required decisions to the correct human authority.
6. After correction, QA verifies the new revision. Pipeline resumption requires fresh evidence and all required binding human decisions.

The event itself cannot halt or resume a pipeline, transition A4, authorize a tool or approve a human request. CI/CD enforcement is a host integration responsibility and must fail closed if verification state is missing, stale or invalid.

Do not require BA and Tech Lead sign-off for every failure. Route business/clinical decisions to the Product Owner or designated clinical authority, architecture decisions to the Software Architect, and QA disposition to the QA Authority. Other decisions go to their accountable human owners.

## Context and evidence integrity

QA and Project Manager operate only within the A5 `ContextPackage` assembled for the exact task, profile, repository and revision. They may request a scoped refresh through Runtime but cannot broaden retrieval themselves.

Verification evidence must carry source revision and provenance. If the implementation changes, evidence tied to the earlier revision is stale and cannot support a Passed verdict for the new revision. Missing context is Blocked/incomplete, never an assumed pass.

## Security and authority boundaries

- QA execution identity is host-bound to read-only tools. Markdown instructions alone cannot enforce read-only access.
- Runtime rejects QA write or side-effecting operations.
- QA cannot alter business rules, product journeys, approved architecture or server-side security configuration.
- All framework-managed side effects remain behind A1.
- A2 remains the only human approval lifecycle; QA does not implement a parallel approval state machine.
- A4 owns task, QA, lease, cancellation and reconciliation state.
- Event transport cannot grant capabilities, issue authority tokens, approve work or transition tasks.

## Required future validation

When the proposed contracts and adapters are implemented, their test matrix must include:

- Risk reference completeness and requirement-to-verification traceability.
- Exact revision matching and stale evidence rejection.
- All four verdict values and invalid/contradictory verdict/evidence combinations.
- Immutable result identity, schema versioning and serialization compatibility.
- Duplicate/out-of-order event delivery and idempotent consumers.
- Worker result identity, assignment binding, replay rejection and exact revision correlation.
- Event publication only after durable A4 evidence persistence.
- Safety-critical failure halts the configured deployment/PR workflow.
- Missing/stale state fails closed; arbitrary event payloads cannot alter lifecycle.
- QA identity cannot write through Runtime or execution-environment adapters.
- Human QA disposition and A2 approval remain separate from agent recommendations.

Unit tests with mocks do not establish Kafka delivery guarantees, durable-store atomicity or real CI/CD enforcement. Those require host adapter integration and conformance testing.
