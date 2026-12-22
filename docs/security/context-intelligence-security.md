# Context Intelligence Security

Context is untrusted input. Retrieval does not imply authorization, and context items cannot issue or carry execution permits, authority tokens or human approvals.

Runtime validates project, repository, task, agent profile and source revision on every returned item. Any mismatch fails the entire assembly operation to avoid accidental cross-scope disclosure. Each source must attribute its items to its own registered stable source ID.

Mandatory items cannot be silently removed to satisfy a budget. If they exceed the available allocation or item limit, assembly fails closed. Optional items may be excluded with a recorded reason. Consumers must not interpret inclusion as approval, correctness, or permission to invoke tools.

Hosts remain responsible for authenticating source implementations, enforcing access controls before retrieval, protecting durable indexes, and ensuring content is safe to pass to the selected model provider.
