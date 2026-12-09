# AXA browser workspace

The local web interface uses the existing LangGraph generation, MCP retrieval,
critic, verified human revision, and SQLite checkpoint workflow. It does not
require Node.js, a frontend build, or an X account.

## Start

From `agentic_project_V1/files`, with your existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe axa_web.py
```

Open **http://127.0.0.1:8000**. Use `--port 8001` if port 8000 is occupied.
The server binds to the loopback interface. Leave the terminal running.

For Ollama, keep the Ollama app/server running. If `ollama serve` says the port
is already in use, the server may already be running. The web settings default
to `axa-local`, `embeddinggemma`, and `http://localhost:11434/v1`, unless your
`files/.env` specifies other models or an endpoint. The selected models must
already be installed. Choose **Settings** to change them before creating a run.

For a hosted OpenAI-compatible provider, put `OPENAI_API_KEY` in `files/.env` and
set its endpoint and model names in Settings. API keys are never returned to the
browser. Your paper content is sent to your configured chat/embedding provider.

## Create and review a thread

1. Drag paper files into the upload area, choose **Browse files**, or choose a
   folder. PDF, DOCX, TXT, Markdown, and HTML are supported, up to 30 files and
   64 MB per run. Folder browsing uploads copies; it does not grant access to
   your filesystem. Main papers and supplements can be labeled individually.
   Avoid adding both a PDF and extracted text of the same paper.
2. Alternatively, select a local paper from `files/documents`. Only its paper
   and supplementary directories are used; reference tweets are excluded.
3. Add optional writing direction and select **Create thread**. The progress
   panel shows model/tool activity, active time, and reported token usage.
4. Select a source tag, such as **M12**, below a post to view its exact retrieved
   passage. Search passages or choose **Show all evidence**. Sources remain
   linked by the same IDs validated by AXA.
5. Select the comment icon on a post to anchor your revision request, or use
   **Review** for whole-thread feedback. Choose **Request revision**. AXA uses
   its existing checklist, validation, retries, and feedback verification before
   returning the candidate to you. A failed revision displays the error and
   preserves the preceding draft.
6. Choose **Accept & save thread**, then **Download thread**. Numbering and
   character counts include the `[i/N]` prefix. **Copy thread** also preserves
   numbering. Nothing is published to X.

Select **Open a saved PEPTIC example** to explore sources and critic feedback
without calling a model. It is explicitly read-only. Its saved in-loop critic
score is different from the independent post-hoc comparison judge's score; the
example contains historical generated output and is not a verified reference.

## Settings and limits

- Model and OpenAI-compatible endpoint; separate embedding model.
- Hybrid, keyword (BM25), or semantic search; retrieval rounds and top-k.
- Chunk size/overlap; target 5–10 posts (default 8).
- Critic assessment, correction budget, target score, and timeouts.
- Human revision budget and writing direction.

The default **manual-review mode** matches the provisional comparison protocol:
score once, defer independent verification, and disable automatic critic
corrections. Relevance and methodology are capped at 5. Turn this mode off to
enable the normal automatic critic correction loop (when the critic is enabled).
Human-requested revision verification remains active in either mode.

Settings are stored in this browser and apply to new runs. Each existing run
keeps its own configuration. Runs created before browser memory support retain
their original disabled-memory behavior.

## Writing memory

**Settings → Writing memory → Use writing preferences** enables loading approved
preferences for new runs and offering new preferences after an accepted,
verified human revision. It is enabled by default for new runs. Turning it off
disables loading, inference, and saving for that run; it does not delete existing
preferences.

After you request a revision, AXA verifies the change and returns the thread for
your review. Choose **Accept & save thread**. If AXA infers reusable preferences,
the Review panel then offers a separate **Remember this for next time?** step:

1. Read each suggested preference, the exact supporting feedback, and rationale.
2. Edit the wording if needed. Every checkbox starts unchecked.
3. Select only the preferences you want, then choose **Save selected preferences**.
   Unselected suggestions are declined. **Skip for now** saves none.

The accepted thread is downloadable while this optional approval is pending.
Acceptance alone never approves a new preference. Failed/unverified revisions
do not qualify for inference. When there are no reusable suggestions or inference
fails, the accepted thread is preserved and the memory result is displayed.

Approved preferences use the same `files/user_preferences.db` store as the CLI.
They are provided to subsequent new runs. Open **Settings → Writing memory** to
view approved entries, **Save edit**, or **Delete**. Edits/deletions affect future
runs; existing checkpoints and historical traces retain their saved state.
Pausing or restarting during approval does not authorize a save: resume the run
and explicitly choose what to remember.

## Saved runs and recovery

Each run has a unique directory at `files/results/web/<run-id>/` containing
uploaded copies, `checkpoint.sqlite`, `run.json`, `state.json`, and `trace.jsonl`.
Accepted threads also have `thread.md`. These generated files are ignored by Git.

**Pause** stops the active job. **Resume checkpoint** recreates clients and
continues from the most recent graph checkpoint. A partially completed node may
run again; already completed nodes are retained. After a server restart, unfinished
runs appear as paused in the sidebar. A job that failed before any checkpoint
was saved must be started again. Failed jobs can be resumed from their saved
checkpoint, but their original run settings are retained.

The UI is for a single local user. It is not an authenticated public hosting
service. Source and generated text are rendered as text; cross-origin browser
requests are rejected. Original files are retained locally, and transcripts may
contain paper text and feedback. Remove a run's directory manually when it is
no longer needed, after stopping its job.

## Verify

From `files`:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_axa_web.py tests/test_axa_graph.py tests/test_checkpointing.py -q -p no:cacheprovider --basetemp=.pytest-tmp-web
```

These tests use offline responses, exercise the browser API and real graph
review adapter, and verify that human feedback still passes through the existing
revision verification logic. They do not measure a live model's writing quality.
