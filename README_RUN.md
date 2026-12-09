# Setup and command-line guide

See [the main README](README.md) for the browser quick start and
[README_WEB.md](README_WEB.md) for review/memory details. Tested on Windows with
Python 3.13.5. No JavaScript build tools are required.

## Environment and models

From the repository root:

```powershell
py -3.13 -m venv files/.venv
.\files\.venv\Scripts\python.exe -m pip install -r files/requirements.txt
if (!(Test-Path files/.env)) { Copy-Item files/.env.ollama.example files/.env }
```

Reuse an existing environment. Activation is optional. In VS Code select
`files/.venv/Scripts/python.exe` using **Python: Select Interpreter**.

Install Ollama, then open its application or run `ollama serve` separately. A
port-in-use message can mean the server is already running. Check it with:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
ollama list
```

Prepare models once from the repository root:

```powershell
ollama pull qwen2.5:7b
ollama pull embeddinggemma
ollama create axa-local -f files/Modelfile.ollama.cpu
ollama create axa-embed-cpu -f files/Modelfile.embedding.cpu
```

CPU Modelfiles avoid requiring a GPU. The example `.env` configures:

```dotenv
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
OPENAI_CHAT_MODEL=axa-local
OPENAI_EMBEDDING_MODEL=embeddinggemma
LLM_TIMEOUT_SECONDS=300
```

The comparison CLI selects `axa-embed-cpu` explicitly; the browser takes its
embedding model from `.env`/Settings. A hosted OpenAI-compatible service can use
its own endpoint, API key and model names. The chat model must support structured
JSON-schema responses. Selected source text goes to that provider. Never commit
`.env` or API keys.

## Source data

Six main-paper texts, reference-thread JSON files and provenance are included.
The historical directory spelling is `ADROMEDA-SHOCK-2`; select `andromeda` in the
CLI. Generation excludes reference tweets and Codex baselines. The submitted
comparison uses only main papers. Supplemental PDFs already in a local checkout
are picked up by the ordinary CLI and change its input corpus.

Use the browser to upload your own paper/supplements. Image-only PDFs require OCR.
The manifests describe original acquisition, including raw PDFs/HTML/media not
shipped in this minimal text-based corpus. See [the data notes](files/documents/README.md).

## Browser

From the repository root:

```powershell
.\files\.venv\Scripts\python.exe files/axa_web.py
```

Open http://127.0.0.1:8000. Use `--port 8001` if necessary. The graph starts/closes
its MCP server automatically; no separate MCP terminal is needed. See the web guide
for source inspection, revisions, consent-based preferences, and checkpoint recovery.

## CLI: ingest without model calls

All remaining commands run from **`files`**:

```powershell
cd files
.\.venv\Scripts\python.exe AXA.py --article peptic --output results/ingestion/chunks.json
```

This exports chunks without chat or embedding calls.

## CLI: generate and review

Start with the provisional manual-review configuration used by the saved comparison:

```powershell
.\.venv\Scripts\python.exe AXA.py --generate --article peptic --mode hybrid --review --manual-review --thread-id peptic-demo-001 --output results/peptic-demo/chunks.json
```

This prints the thread, exports chunks, and saves checkpoints in `axa_checkpoints.db`.
Reusing a thread ID resumes an unfinished run; a completed ID returns its saved
state. Use a new ID for an independent run. This command does not save `thread.md`;
the browser and trial runner do.

During review: **V** views the thread, **E3** shows post 3's evidence, **S** shows
critic details, **N** requests revision, **Y** accepts, and **C** cancels. After a
verified accepted revision, memory suggestions require a separate **Y** to save.
`--no-memory` disables memory loading, inference and saving.

For a run that saves the numbered thread, full state, model/tool traces, usage,
and elapsed time, use the trial runner. This smaller first-run example disables
the automatic critic; human-requested revision verification remains active:

```powershell
.\.venv\Scripts\python.exe run_local_trial.py --article peptic --embedding-model axa-embed-cpu --review --no-critic --output results/my-first-thread
```

Omit `--no-critic` for the normal critic/correction loop (up to five rounds below
average 9). It can be slow/unreliable with the small local model.
`--critic-iterations 0` disables automatic corrections but keeps verification;
`--manual-review` in `AXA.py` explicitly defers independent verification and caps
the scientific scores. These are different configurations.

## Memory and troubleshooting

The browser and CLI share `user_preferences.db`. View/edit/delete entries in
**Settings > Writing memory**, or use the CLI:

```powershell
.\.venv\Scripts\python.exe -m utils.preference_utils list
.\.venv\Scripts\python.exe -m utils.preference_utils --help
```

Deleting preferences changes future runs, not historical traces/checkpoints.

- Connection refused on 11434: start Ollama and check `/api/tags`.
- Model missing: run `ollama list`, then pull/create the aliases above.
- Hybrid search fails: check the embedding model; keyword mode helps isolate it.
- UI port occupied: use `--port 8001`.
- Pytest temp permissions: use the project-local `--basetemp` path in the README.
- Invalid draft/revision: inspect the error and trace; a valid citation ID alone
  does not prove its claim. The previous draft is preserved on failed revision.
- No memory prompt: a verified human revision and thread acceptance are required.
  Existing runs created with memory off keep that setting.

[Evaluation commands](docs/EVALUATION.md) | [20-case catalog](docs/EVALUATION_CASES.md) |
[MCP details](files/RETRIEVAL.md)
