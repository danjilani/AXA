# Final AXA block architecture

- [PNG](AXA_Architecture_Final.png): high-resolution image for slides and documents.
- [SVG](AXA_Architecture_Final.svg): scalable vector image with editable text.
- [PDF](AXA_Architecture_Final.pdf): standalone vector export.
- [Mermaid](AXA_Architecture_Final.mmd): editable logical architecture, with a layout
  that depends on the Mermaid renderer.
- [Python renderer](render_architecture.py): source for the styled PNG/SVG/PDF.

The figure was checked against `AXA.py`, the MCP retrieval server, critic and
verification utilities, preference storage and the comparison evaluator.

The diagram distinguishes capabilities implemented in the application from the
configuration evaluated in the final comparison:

- Solid paths show the core application/data connections.
- Dashed paths are optional or deferred. In `--manual-review` evaluation, the critic
  scores once, automatic corrections are disabled, independent factual verification
  is deferred, and scientific criteria remain capped at 5.
- Interactive human review and preference memory are disabled in the comparison
  runner. The general application supports both. Preference writes require a
  verified human revision, thread acceptance and separate explicit save approval.
- Paper content is untrusted data. Reference threads enter only the evaluator,
  never the writer's retrieval index. Logical boxes do not imply OS sandboxing.
- Generated drafts/status and traces can be saved without human acceptance;
  saving an artifact is not publication or a factual-quality approval. No X
  publishing capability is connected.

Checkpoint recovery and preference memory are separate SQLite stores. Live model
clients and MCP sessions are runtime dependencies rather than checkpointed state.
The separate evaluator compares AXA Final, tagged v1, the fixed Codex full-paper
baseline and AXA without the critic using the same selected paper evidence.

Rebuild from the project directory with a Python environment containing matplotlib:

```powershell
python -B files/diagrams/render_architecture.py
```

The renderer uses Windows' Segoe UI font, checks that block text fits, and writes
all three export formats. No model calls or changes to application data occur.
Matplotlib is a diagram-authoring dependency, not a new application requirement.

Suggested report caption:

> AXA final architecture. LangGraph coordinates bounded query planning, hybrid
> MCP retrieval, thread generation and critique. Checkpoints support recovery;
> separately approved preferences provide persistent memory. The evaluated
> manual-review configuration returns provisional scores and unresolved issues
> while deferring independent factual verification and automatic correction.
