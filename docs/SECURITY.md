# Access, human control, and remaining risks

AXA reads selected local documents, runs a local MCP retrieval subprocess, calls
configured chat/embedding providers, and writes local artifacts/checkpoints.
It has no X publishing integration, arbitrary model-controlled shell, or browser
automation tool. MCP provides a tool protocol, not an operating-system sandbox.

Paper content, retrieved passages, drafts, feedback and model JSON are untrusted.
Prompts separate data from instructions; tool/schema checks bound arguments and
source IDs. Returned IDs are resolved against the canonical local corpus. A valid
ID does not establish that a passage supports a claim. Numerical/length checks
and optional sentence/result-table verification can fail or miss interpretation
errors. Human source review remains necessary.

The human revision loop builds/verifies a checklist, retains the preceding draft
on failure, and bounds retries. A thread's acceptance is separate from permission
to store inferred preferences. Browser suggestions start unchecked; only explicitly
selected preferences are saved. The shared preference store can be viewed, edited,
or deleted. Existing checkpoints/traces retain historical data after a preference
is deleted; a partially completed node may run again after recovery.

The web server binds to loopback, checks browser origins/hosts, bounds uploads and
renders source/model content as text. It is a single-user local app, not an
authenticated public deployment. A configured remote provider receives selected
text. Traces can contain paper content and reviewer feedback. Credentials,
personal memory, uploads, checkpoints, environments and ordinary runs are ignored
by Git. Submitted traces are selected public-paper experiment records, not live
user sessions.

Security and control tests use scripted responses where specified. Passing them
demonstrates the tested software contracts, not general resistance to prompt
injection or a guarantee of factual correctness. The provisional evaluation caps
scientific scores and defers factual verification; it must not be treated as a
clinical decision system.
