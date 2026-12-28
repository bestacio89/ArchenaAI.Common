# Architecture Diagrams

Mermaid source diagrams are maintained with the architecture and security documentation. They are reviewable governance artifacts, not executable policy.

## Agent and task contracts
- [QA verification governance](qa-verification-governance.mmd): shows risk-to-verification traceability, the proposed typed VerificationResult and event contracts, A4 durable state authority, human QA disposition and host CI/CD escalation boundaries.
- [Agent profiles and structured task contracts](agent-profile-and-task-contracts.mmd): separates Kernel descriptive contracts from Runtime enforcement.
- [Human authority and agent responsibility](human-authority-and-agent-responsibility.mmd): distinguishes human decision ownership from AI specialist responsibilities.
- [Specialist agent collaboration](specialist-agent-collaboration.mmd): shows the ten A6 specialist profiles, the A3-to-A4 contract spine, human counterparts and governed PM Git/PR proposal path, operational handoffs, DBA/Backend boundary, QA read-only review, mandatory lifecycle participation and human authority boundary.

## Human approval and governed actions
- [Human approval lifecycle](human-approval-lifecycle.mmd): request state machine and terminal transitions.
- [Governed execution with approval](governed-execution-with-approval.mmd): sequence across the planner, Runtime gateway, trusted host identity, approval service, durable ledger and governed action.

## Deterministic task orchestration
- [Task execution lifecycle](task-execution-lifecycle.mmd): durable states, QA barriers, human QA Authority disposition and uncertain-outcome reconciliation.
- [Task execution sequence](task-execution-sequence.mmd): submission, atomic scheduling claim, specialist execution and governed action invocation.

## Model provider integration
- [Model provider integration](model-provider-integration.mmd): shows explicit provider resolution, provider-specific SDK isolation, normalized model I/O and the untrusted tool-proposal boundary.

## Context intelligence
- [Context assembly](context-intelligence.mmd): scoped retrieval, validation, deterministic ranking, deduplication and budget enforcement.

## Governance rule
Changes to a diagram require corresponding implementation and security-documentation review. Runtime contracts, validators and atomic durable-store transitions remain authoritative.
