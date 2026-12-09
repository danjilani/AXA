# AXA - Research Thread Studio

AXA turns an academic paper into an evidence-linked X thread. It uses LangGraph
to plan searches, retrieve passages through a local MCP server, draft posts, and
handle critic and human revisions. You inspect the evidence and approve the
thread. AXA saves drafts locally; it does not publish to X.

**[Demo video](https://youtu.be/j3j8aKlg9rg)** | **[Final report (PDF)](REPORT_FINAL.pdf)** |
[Report source](REPORT_FINAL.md) | [Saved comparison](submission/comparison/summary.md) |
[Time and tokens](submission/comparison/usage_summary.md)

## Quick start on Windows

Tested with **Python 3.13.5**, PowerShell, Git, and Ollama. Run these commands
from the cloned repository root (the directory containing this README).

```powershell
py -3.13 -m venv files/.venv
.\files\.venv\Scripts\python.exe -m pip install -r files/requirements.txt
```

Reuse an existing virtual environment instead of recreating it. Prepare the local
models once; Ollama must be installed and running:

```powershell
ollama pull qwen2.5:7b
ollama pull embeddinggemma
ollama create axa-local -f files/Modelfile.ollama.cpu
ollama create axa-embed-cpu -f files/Modelfile.embedding.cpu
```

Create local configuration without overwriting an existing `.env`, then start AXA:

```powershell
if (!(Test-Path files/.env)) { Copy-Item files/.env.ollama.example files/.env }
.\files\.venv\Scripts\python.exe files/axa_web.py
```

Open **http://127.0.0.1:8000**. Leave the terminal running. If Ollama is not
running, start the Ollama app or run `ollama serve` in a separate terminal. An
"address already in use" message usually means it is already serving.

## Use the application

1. Select a bundled paper, browse files/a folder, or drag in a PDF, TXT, Markdown,
   DOCX, or HTML document. Mark supplemental files as supplements.
2. Open **Settings** to select models, retrieval strategy, post target, timeouts,
   critic behavior, and writing memory. Hosted OpenAI-compatible providers can be
   configured with a key in `files/.env`. Text goes to the configured provider.
3. Choose **Create thread**. Click a post's source tag to inspect its supporting
   passage. Use the comment button for feedback about that post.
4. Request revisions, review the verification result, then **Accept & save** and
   download the numbered thread. Thread acceptance does not approve memory writes.
5. After a verified revision, AXA may suggest reusable writing preferences. Edit
   and explicitly select what to save, or skip. Manage approved preferences in
   **Settings > Writing memory**. Recent runs support SQLite pause/resume.

**Just exploring?** Open the saved PEPTIC example in the UI. That read-only example
makes no model calls and works without Ollama. Six bundled paper texts and
reference threads make a fresh clone self-contained for tests and comparison.
Raw PDFs, duplicate HTML, supplementary downloads, and media are not needed for
the main-paper comparison and are not included.

## Test and evaluate

These offline tests do not require Ollama, credentials, or paid API calls:

```powershell
cd files
.\.venv\Scripts\python.exe -B -m pytest tests AXA_final_test.py AXA_test.py -q -p no:cacheprovider --basetemp=.pytest-tmp-local
```

The [20-case catalog](docs/EVALUATION_CASES.md) describes the named final cases.
They exercise the graph, MCP, retrieval, checkpointing, approval, and memory with
scripted model responses where specified; they are not 20 real-model quality trials.

Read [the evaluation guide](docs/EVALUATION.md) to inspect the saved 60 comparison
attempts, refresh metrics without a model, or run a new experiment. Local-model
generation/judging can take substantial time; start with its one-paper command.

## Repository map

| Location | Contents |
|---|---|
| `files/AXA.py`, `files/utils/`, `files/prompts/` | Agent, validation, retrieval, revision, memory |
| `files/axa_web.py`, `files/web/` | Local web server and browser UI |
| `files/retrieval_server.py` | MCP tools, launched automatically by the graph |
| `files/documents/` | Six paper texts, human references, provenance, fixed baselines |
| `files/tests/`, `files/AXA_final_test.py`, `files/AXA_test.py` | Regression suite and named cases |
| `submission/` | Scores, threads, evidence, traces, test results, checksum manifest |
| `files/diagrams/` | Final architecture and editable diagram/report renderers |
| `docs/` | Evaluation cases, methodology, verification design, security |

[CLI and detailed setup](README_RUN.md) | [Web UI and memory](README_WEB.md) |
[Architecture](files/diagrams/AXA_Architecture_Final.pdf) | [Security](docs/SECURITY.md)

## Results and limits

The saved comparison uses local `axa-local` generation/judging and a fixed Codex
full-paper baseline. AXA variants have three attempts per paper; Codex has one.
Ties with the human-reference mean pass. The reported manual-review protocol
disables automatic critic corrections and caps relevance/methodology at 5 pending
verification. Scores are provisional ratings, not evidence of clinical accuracy.
PEPTIC and inspected debugging cases are development evidence, not untouched
held-out data. See the report for coverage, failures, and interpretation.

The application supports automatic critic corrections in other configurations;
that is distinct from the saved experiment. Reference threads enter evaluation,
not writer retrieval. Preference saving requires separate approval in both UIs.
The local browser interface is not an authenticated public service.

## Implementation and verification

- **Models:** local Qwen2.5 7B and EmbeddingGemma through configured aliases. Codex
  assisted development and authored the fixed baseline; its exact baseline model
  ID and token usage were unavailable.
- **Validation:** offline tests and actual-model comparison artifacts are included
  under `submission/`. Scripted tests validate software contracts, not scientific
  accuracy. Browser controls were checked with offline responses.
- **Known limitation:** generation can fail on length/numeric checks. The judge can
  miss scientific errors or produce incorrect explanations. Human source review
  remains necessary before sharing a thread.

## Comparison with sample projects

AXA uses [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview),
LangChain, and the [MCP SDK](https://modelcontextprotocol.io/docs/learn/architecture).
The [Hugging Face agentic-RAG example](https://huggingface.co/docs/smolagents/examples/rag)
provided architectural context. Contributions include the paper-to-thread task,
hybrid MCP retrieval, source-linked validation, verified revision, separate memory
consent, checkpoint recovery, review UI, and version/baseline evaluation. See the
report for the detailed comparison and references.

The first submission is retained in the **`v1` Git tag**. Historical debug runs,
environments, credentials, caches, and checkpoints are excluded from this submission.
[Submission contents and reproduction notes](submission/README.md).
