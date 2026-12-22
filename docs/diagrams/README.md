# Architecture Diagrams

The diagrams in this directory are maintained as Mermaid source files and are reviewed alongside the architecture and security documentation.

## Human approval

- [Human approval lifecycle](human-approval-lifecycle.mmd): request state machine and terminal transitions.
- [Governed execution with approval](governed-execution-with-approval.mmd): sequence across the planner, Runtime gateway, trusted host identity, human approval service, durable ledger and governed action.

The Markdown architecture documents also embed the diagrams for convenient reading. Keep the standalone source files synchronized with those embedded versions when the lifecycle changes.

## Governance rule

A diagram is explanatory, not an executable policy source. Runtime contracts, validators and atomic durable-store transitions remain authoritative. Any change to a diagram must be accompanied by corresponding implementation and security-documentation review.
