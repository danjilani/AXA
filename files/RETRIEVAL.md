# Run retrieval through MCP

The current graph includes critic-driven correction before human review. Defaults
are five automatic correction rounds while the average critic score is below 9,
with an eight-post target and a 5–10 substantive-post range. A critic-requested
evidence gap triggers a new query/retrieval before revision. The separate initial
retrieval budget still defaults to three rounds; automatic corrections can add at
most one search each. See `../README_RUN.md` for current controls and loop statuses.
Use `--critic-iterations 0` for scoring without automatic correction.
Within that same budget, scores below 5 or an explicit catastrophic factual-error
flag trigger fresh outline planning and a `regenerate_thread` tool call. The old
draft is omitted from those prompts, retained in critic history, and only replaced
after a validated generation succeeds. Missing evidence is retrieved first.

Run these commands from `agentic_project_V1/files` with the project's virtual environment active.

## Fully local Ollama hybrid search

With Ollama running, download both a chat model and an embedding model:

```powershell
ollama pull qwen2.5:7b
ollama pull embeddinggemma
ollama create axa-local -f Modelfile.ollama
```

Use the values in `.env.ollama.example` in your `.env` for ordinary graph commands. `OPENAI_BASE_URL` directs compatible API requests to Ollama; the key is a placeholder. `OPENAI_EMBEDDING_MODEL` selects a separate embedding model (default is `text-embedding-3-small` for hosted OpenAI). Embedding inputs are sent as strings, supporting local compatible servers. The chat request timeout defaults to 60 seconds and can be raised using `LLM_TIMEOUT_SECONDS`.

To save a trial with hybrid retrieval, full final state, thread text, model-call traces, token counts when returned by Ollama, and elapsed time:

```powershell
python run_local_trial.py --output results/peptic_ollama_trial_1
```

The trial runner explicitly points both chat and embeddings to localhost and does not require modifying `.env`. It uses temperature 0, no chat-client retries, up to three drafting rounds, and five hybrid results per search. Pick a new output folder per run to keep traces separate. A failure still records `run.json` and model outputs received so far. Generating valid JSON/citation IDs is separate from factual correctness: inspect the supplied passages and generated claims before evaluating the result.

On the tested GTX 1050 Ti setup, GPU inference failed with an unsupported CUDA PTX toolchain. The trial was completed on CPU using these aliases (no driver changes were made):

```powershell
ollama create axa-local -f Modelfile.ollama.cpu
ollama create axa-embed-cpu -f Modelfile.embedding.cpu
python run_local_trial.py --embedding-model axa-embed-cpu --output results/peptic_ollama_cpu_trial
```

The MCP client explicitly forwards model endpoint/key/embedding settings to the server subprocess, including settings supplied only in the parent's environment.

## Generate a thread with the AXA graph

`AXA.py` now implements the four generation nodes after loading and chunking:

```text
Get Documents -> Chunk Documents -> init_llm -> gen_query -> retrieve_chunks -> gen_thread
                                                   ^                              |
                                                   +---- incomplete, under limit -+
```

`init_llm` creates the shared chat model and initializes draft state. `gen_query` uses the task, current draft, previous searches, and collected evidence to plan the next query. `retrieve_chunks` invokes MCP search and accumulates unique source chunks. `gen_thread` revises the entire draft with the available evidence, returning posts, supporting chunk IDs, a short explanation, and a completion flag.

Set `OPENAI_API_KEY` and `OPENAI_CHAT_MODEL` in `.env`, then run:

```powershell
python AXA.py --article peptic --generate --keyword-only --max-iterations 3
```

This makes LLM calls for planning/drafting, with BM25 retrieval. Omit `--keyword-only` to use hybrid retrieval and embedding API calls. Optional `--thread-file current_thread.txt` resumes work from draft text; `--task-file task.txt` supplies writing instructions. `--model` overrides the model environment variable; `--k` controls retrieval results. Without `--generate`, `AXA.py` retains the original ingestion/export behavior and makes no model calls.

Edit `prompts/query_planner.txt` and `prompts/thread_generator.txt` to change the node instructions. Draft posts and evidence references are returned separately in `thread_posts`; `current_thread` contains the readable draft. Each generated post is limited to 280 Python characters, including any numbering; this is not X's weighted character-count algorithm. Output is local and nothing is published.

### Human review and revision tool

Add `--review` to enable terminal review after the automatic retrieval/drafting loop:

```powershell
python AXA.py --article peptic --generate --review --max-revisions 3
```

For the local CPU models and saved model/tool traces:

```powershell
python run_local_trial.py --model axa-local --embedding-model axa-embed-cpu --review --max-revisions 3 --output results/peptic_review_1
```

Review displays the draft, its completion status, per-post citation IDs, and retrieved
passages. Enter Y to accept, N to supply feedback, or C to stop without accepting.
Feedback invokes the local LangChain `revise_thread` tool, then displays the revised
draft for review again. This is an explicit tool invocation by the graph, rather than
model-selected tool calling. It uses the existing retrieved evidence and does not run
another search. Requests requiring missing facts may therefore remain incomplete.

The tool validates the revised posts and citation IDs before replacing the draft.
On a revision-tool error, the graph retries up to three times (one initial call plus
three retries). Each attempt is traced separately. If all four calls fail, the
previous draft is preserved and returns to human review with `stop_reason=revision_error` and
the last error in `revision_error`. `revision_tool_attempts` records the number of
calls for the latest requested revision. Retries count as one requested revision.
Validation failures now supply `revision_correction` on the next attempt: specific
field errors or invalid citation IDs, the failed output when available, allowed
source IDs, and the required output schema. The model is instructed to correct
those issues while preserving reviewer feedback and evidence constraints. Timeouts
and other operational errors do not add model correction instructions; they retry
the current request. Human revisions now also require a fixed feedback checklist
and independent verification of requested edits and cited evidence. Unchanged
requested edits, unsupported claims, and failed verification trigger correction;
all attempts share the same four-call writer budget. Failure returns the previous
draft and unresolved items to review. See `README_RUN.md` for current details.
The original accepted draft is replaced only after validation and verification.
Human-requested revisions
have their own limit (default 3, maximum 20); reaching it and requesting another
revision ends with `revision_limit`. `human_approved` records user acceptance separately
from the model's `complete` assessment. Acceptance never publishes anything.

Without `--review`, generation remains unattended. Programmatically use
`run_axa(..., review=True, callbacks=[...])`. The trial runner's `model_calls.jsonl`
now also contains tool arguments, results, errors, and durations; revision model calls
inherit the same trace callback. `AXA.py` alone does not save a trace file.

The loop stops when the model marks the draft complete, when no evidence is returned, or at `max_iterations` (default 3, maximum 20). At the limit, an incomplete draft stays `complete=false` with `stop_reason=iteration_limit`. Completion is the model's assessment, not an independent factual evaluation. Missing/invalid model output, unknown source IDs, and MCP errors stop the run. Citation validation confirms IDs exist in retrieved evidence; it does not establish that every claim is supported.

Programmatic usage is `await AXA.run_axa(initial_state, ...)`. The graph has async nodes, so use this wrapper instead of `axa.invoke()`. The wrapper manages one MCP server/session across the loop and closes it afterward. Model clients, tools, and sessions live in `AXAContext`, outside graph state; state contains the draft, evidence, counters, and completion status. Optional injected `llm` and `search_tool` dependencies support offline tests. Each run builds a fresh in-memory index, and embeddings are not cached. This is a bounded drafting workflow; persistent recovery, trace/cost reporting, and evaluation remain separate project work.

1. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Export one paper and its supplements into a chunk snapshot:

   ```powershell
   python AXA.py --article peptic
   ```

   Supported names: `peptic`, `vitamins`, `andromeda`. Omitting `--article` prompts for a selection. Only `paper/paper.txt` and supplementary PDFs are ingested; reference tweets are excluded. The default snapshot is `files/chunks.json`; `--output` chooses another path. Each export replaces the selected output snapshot.

3. Test BM25 over the complete LangGraph/MCP connection without credentials or API calls:

   ```powershell
   python retrieval_client.py --keyword-only --query "primary outcome mortality" --k 5
   ```

4. To enable semantic and hybrid search, copy `.env.example` to `.env` and set your actual `OPENAI_API_KEY`. Then run:

   ```powershell
   python retrieval_client.py --query "primary outcome mortality" --mode hybrid
   ```

   The server builds OpenAI embeddings at startup. Each new client invocation starts a new server and rebuilds embeddings, which incurs API usage. Keep one MCP session open for multiple graph/tool calls. Embeddings are not persisted or cached yet. Keyword-only mode makes no embedding requests.

The client starts `retrieval_server.py` automatically using the same Python interpreter, so no second terminal or port is needed. Running the server directly waits for an MCP client; it is not an interactive search prompt. Do not print to server stdout because stdio carries protocol messages; use stderr for diagnostics.

## Tools and graph integration

### Plan a query from your current thread

Without `--query`, the retrieval graph now runs:

```text
START -> Plan next query (LLM) -> Retrieve evidence (MCP) -> END
```

Set `OPENAI_API_KEY` and `OPENAI_CHAT_MODEL` in `.env` to your credentials and a chat model supporting JSON-schema structured output. The graph makes one planning model call, receives a validated `query_text` and short `reason`, then searches the indexed paper. The CLI prints `search_text`, `query_reason`, and the evidence records.

```powershell
# Start with an empty draft and BM25 retrieval (the planner still calls the LLM).
python retrieval_client.py --keyword-only

# Plan the next search from a draft you have written/generated.
python retrieval_client.py --keyword-only --thread-file current_thread.txt

# Use hybrid retrieval after planning.
python retrieval_client.py --thread-file current_thread.txt --mode hybrid
```

`current_thread.txt` is your evolving draft, not the author-written reference thread reserved for evaluation. An empty draft is supported. `--task-file my_task.txt` supplies your overall writing instructions, and `--model MODEL_NAME` overrides `OPENAI_CHAT_MODEL`. Edit `prompts/query_planner.txt` to adjust the planner's role and evidence-selection instructions; `DEFAULT_THREAD_TASK` in `utils/query_utils.py` supplies the default writing task.

From Python, call `await retrieve(current_thread=draft_text, task_prompt=your_task)` to plan and search. An explicit positional `search_text` or CLI `--query` bypasses planning, preserving the manual search workflow. This graph performs one planning/retrieval step; drafting the next post, iterative query history, and a stopping rule are future nodes.

Query planning uses an LLM even when retrieval is `--keyword-only`. For a fully offline/manual run, supply both `--query` and `--keyword-only`. There is no extra dependency for planning: `langchain-openai` and `pydantic` are already listed. The planner has a 60-second API timeout and at most one client retry; malformed structured output stops the graph instead of issuing an empty search.

- `search_paper(query_text, k=5, mode=None)`: returns matching chunk text, IDs, file paths, document names, and source categories. The default is hybrid, or keyword when the server has `--keyword-only`. Explicit modes: `keyword`, `semantic`, `hybrid`. `k` must be between 1 and 20.
- `get_chunk(chunk_id)`: reads a known indexed chunk; unknown IDs produce MCP tool errors.

`retrieval_client.retrieve()` demonstrates async LangGraph planning and retrieval nodes invoking an adapted MCP search tool. Its `search_text` is a search phrase; the overall paper-to-thread instruction can remain constant. Keep the MCP session open for the complete graph invocation. Use `await graph.ainvoke(...)` for graphs containing async MCP nodes.

`MCPVectorDB` remains an ordinary retrieval backend; `retrieval_server.create_server()` wraps it with FastMCP. The server owns the in-memory indexes, independently of the ingestion process. Search methods on the backend return IDs, and the server resolves these into readable evidence. No model chooses tools in this demonstration yet: it is a retrieval integration to build on, not the complete agentic paper-to-thread application.

## Semantic similarity evaluation

With Ollama running and the CPU aliases installed, generate **three independent
runs for each of the three papers** (nine runs total), with no human review or
revision, then score them:

```powershell
python AXA_eval.py --mode generate --threshold 0.80 --output evaluation_results/semantic_trial_1
```

This can take considerable time on CPU: each trial loads/indexes the selected
paper and supplements again. The per-trial wall-clock cap defaults to 1800 seconds
(`--trial-timeout`), and individual model requests default to 300 seconds
(`--timeout`). `--iterations`, `--k`, `--model`, `--embedding-model`, and `--endpoint`
are configurable. Defaults are local `axa-local` and `axa-embed-cpu`; no hosted
endpoint is used by default. The current generator uses temperature 0; repeated
runs can produce identical outputs. Scoring uses the same embedding model for
both texts and cosine similarity, not an LLM grader.

Before launching trials or scoring saved runs, the evaluator checks the server's
model inventory. If Ollama is stopped or a required model is missing, it exits
with a setup message instead of creating nine failed trials. Start the Ollama app,
or keep `ollama serve` running in another terminal. Existing failed evaluation
reports are retained; use a new output directory after correcting setup errors.

Alternatively, prompt for three saved results folders per paper:

```powershell
python AXA_eval.py --mode existing --threshold 0.80 --post-index 1 --output evaluation_results/saved_trial_1
```

`--post-index` selects a 1-based post from each result's `state.json/thread_posts`
(default: first post). If structured state is unavailable, blank-line-separated
paragraphs in `thread.md` are treated as posts. Selection is fixed before scoring;
the script does not pick whichever post gets the highest score. Blank folder input
means a missing/failed attempt. Existing folders with recorded revisions or a
different paper identity are rejected. Legacy folders without provenance metadata
can be evaluated but are explicitly marked unverified in the JSON report.

To avoid interactive prompts, supply `--results-json selections.json`. It must map
`peptic`, `vitamins`, and `andromeda` to exactly three folder strings, null slots,
or objects such as `{"folder": "results/run_1", "post_index": 2}`. Relative paths
in that manifest are resolved relative to the manifest file's directory.

References default to `documents/codex_tweets/{PEPTIC,VITAMINS,ANDROMEDA-SHOCK-2}.md`.
Use `--reference-dir` for a directory with alternate plain-text reference posts
using those filenames. Codex examples are comparison references, not verified
author ground truth. For a valid comparison, select your references, post-selection
rule, and threshold before examining scores. The default 0.80 is uncalibrated;
calibrate on separate examples. Similarity does not establish factual correctness,
numerical accuracy, or full coverage of the paper.

The output contains `evaluation.json`, `evaluation.md`, and (in generate mode)
`runs/<paper>/attempt_<n>/` with the usual model/tool traces and generation outputs.
Score >= threshold passes. Each paper's observed `pass@3` is 1 if any of its three
runs passes; `pass^3` is 1 if all three pass. Macro metrics average those outcomes
across the three papers. Missing runs, duplicates, timeouts, generation errors,
revised runs, and scoring errors count as failures rather than being omitted.
JSON includes the exact selected posts, reference hashes, provenance, configuration,
errors, and elapsed times. Scoring token usage is unavailable through the embedding
adapter. Use a new output directory for each evaluation.

## Offline test commands

`AXA_test.py` contains ten ordered evaluation cases: loading/cleaning, loading
errors, chunking, thread schema, ingestion/source isolation, retrieval modes, real
MCP tool calls, graph limits/missing evidence, revision correction/retry exhaustion,
and human feedback. Each test docstring defines its input, starting state, and
binary PASS rule. Model responses and embeddings are simulated; this suite does
not replace actual-model quality evaluation.

```powershell
python -m pytest AXA_test.py -q -p no:cacheprovider
python -m pytest AXA_test.py tests -q -p no:cacheprovider --junitxml=evaluation_results/AXA_offline_results.xml
```

The saved JUnit XML records per-case results and elapsed times for the combined
suite. Assistant-written single-post baseline examples and their measurement
limitations are in `documents/codex_tweets/BASELINE_METRICS.md`.

```powershell
python -m pytest tests -q -p no:cacheprovider
```

These checks cover ingestion IDs, validation, incremental indexing, keyword/semantic/hybrid retrieval with deterministic test embeddings, preservation of indexes on embedding failure, and a real local MCP stdio round trip. They do not measure hosted embedding quality or generated-thread accuracy.
