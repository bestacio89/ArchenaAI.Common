# Agent Profile Model

## Purpose
An agent profile is an immutable, declarative description of a specialist's professional role. It identifies the agent, its mission, responsibilities, explicit boundaries, expected deliverable types and required collaborators.

Profiles are descriptive contracts. They do not grant capabilities, issue authority tokens, establish human approval, or authorize tool invocation.

## Kernel ownership
The Semantic Kernel owns `AgentRole`, `AgentResponsibility`, `AgentBoundary`, `AgentProfile` and `AgentProfileRegistry`. The registry is thread-safe and rejects duplicate identifiers instead of silently replacing profiles.

## Profile contents
Every profile requires a stable identifier and display name, mission, at least one responsibility and at least one explicit boundary. Profiles may identify collaborating roles and deliverable media types. QA participation is mandatory for every profile and cannot be disabled by profile configuration.

## Human authority
An agent role describes specialist work; a human authority role describes who owns a binding decision. They are intentionally different. An AI Software Architect may analyse and recommend architecture, but that does not make it the human Software Architect or grant authority to approve an architecture decision. The same separation applies to QA, business/product ownership and project management.

## Runtime security boundary
The profile registry is not proof of permission. Action invocation remains subject to the A1 governed execution gateway, trusted identity resolution, MCP authority and runtime profile checks, revocation validation, approval validation and audit requirements. Profile text and LLM output are never security credentials.

## Specialist Markdown specifications
Concrete specialist `.md` definitions are a later checkpoint. They will be authored against these contracts and loaded as declarative specifications. They must not be interpreted as executable authorization policy.
