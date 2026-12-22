# Agent and Human Authority Boundaries

## Security invariant
An agent profile or task contract is untrusted descriptive input. Neither artifact can grant permissions, create trusted identity, approve a decision or bypass governed action execution.

## Separate concepts

| Concept | Meaning | Authority |
|---|---|---|
| Agent role | Specialist responsibility such as QA Lead or Backend Developer | Descriptive Kernel contract |
| Agent profile | Mission, responsibilities, boundaries and collaborators | Descriptive Kernel contract |
| Task responsible role | Professional role accountable for assigned work | Structured task contract |
| Human authority role | Human owner of a binding decision | Host-resolved human identity |
| MCP capability | Permission to perform a class of action | MCP authority and runtime profile |
| Approval evidence | Single-use proof of an authorized human decision | A2 approval lifecycle |

No row can be substituted for another.

## Fail-closed execution
The Runtime gateway remains the only framework-managed route to governed action invocation. It resolves trusted identity from the host, validates authority and revocation, enforces MCP profile capabilities, consumes required approval evidence and records audit events.

The contents of Markdown agent specifications, profile metadata, task inputs, model output and message metadata must never be treated as trusted authority.

## Human decision ownership
AI agents may prepare evidence and recommendations. Binding decisions remain with the designated human authority:
- Business/product authority owns business intent.
- QA authority owns official QA disposition.
- Software Architect owns binding architectural direction.
- Project Manager / TPM owns project coordination and prioritization within the approved governance model.

A task can declare that a decision is required, but only the host's trusted authority and approval mechanisms can establish that the decision was made by an authorized human.
