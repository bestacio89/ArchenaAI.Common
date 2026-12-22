# A5 — Context Intelligence

## Purpose

Context Intelligence assembles a deterministic, bounded and provenance-aware context package for a specific task and agent. It is an input-selection service, not an execution engine, authority provider or memory database.

## Boundaries

- Kernel owns immutable context request, item, budget, selection and package contracts.
- Runtime owns source invocation, scope validation, ordering, deduplication and budget enforcement.
- Context sources are host-provided through `IContextSource`. A source must return records attributed to its own stable source identifier.
- The host may adapt project indexes, task contracts, repository evidence and legacy memory providers without coupling Kernel contracts to a storage or model vendor.
- A5 does not change A1 governed execution, A2 human approval, A3 task contracts or A4 task lifecycle semantics.

## Isolation

Every request and item carries project, repository, task, agent-profile and source-revision identity. Runtime rejects a candidate if any of these values differs. It does not silently broaden scope or treat a mismatch as a harmless ranking issue. Context content never grants capabilities, authority tokens or approval.

## Deterministic assembly

Sources are invoked sequentially in ordinal source-ID order. Candidates are ordered by mandatory status, descending priority, source ID and item ID. Normalized duplicate content is included only once. Selection decisions retain explicit reasons for inclusion, duplicate suppression and budget exclusion.

Mandatory context is never silently dropped: if mandatory content cannot fit the configured allocation or item limit, assembly fails closed. Optional content is excluded when a hard limit is reached.

## Budget semantics

The configured maximum reserves capacity for instructions and model output. Only the remaining allocation is available to context items. A provider-neutral conservative character estimator is supplied as a fallback; it is an estimate, not a model tokenizer guarantee. Hosts should register a provider-specific tokenizer when one is available. The runtime still enforces the estimator's reported allocation and item count.

## Concurrency and cancellation

Assembly state is local to each call. Registered sources are immutable snapshots, invoked sequentially to preserve deterministic ordering. Cancellation is checked before and between source retrieval and candidate selection. Sources must honour the supplied token.

## Non-goals

A5 does not introduce durable storage, vector database selection, provider SDK integration, worker transport, Kafka changes or a new task execution loop. It does not refactor all legacy memory implementations; they can be integrated behind scoped context sources and modernized in a separate bounded checkpoint.
