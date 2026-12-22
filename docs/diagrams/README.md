# Architecture Diagrams

The diagrams in this directory are maintained as Mermaid source files and are reviewed alongside the architecture and security documentation.

## Agent and task contracts
- [Agent profiles and structured task contracts](agent-profile-and-task-contracts.mmd): separates Kernel descriptive contracts from Runtime enforcement.
- [Human authority and agent responsibility](human-authority-and-agent-responsibility.mmd): shows binding human decision ownership alongside AI specialist responsibilities.

## Human approval
- [Human approval lifecycle](human-approval-lifecycle.mmd): request state machine and terminal transitions.
- [Governed execution with approval](governed-execution-with-approval.mmd): sequence across the planner, Runtime gateway, trusted host identity, human approval service, durable ledger and governed action.

## Governance rule
A diagram is explanatory, not an executable policy source. Runtime contracts, validators and atomic durable-store transitions remain authoritative. Any change to a diagram must be accompanied by corresponding implementation and security-documentation review.
