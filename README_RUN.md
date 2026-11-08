# Running and evaluating AXA

AXA loads an academic paper and supplements, uses iterative hybrid retrieval to draft an X thread, and optionally accepts human feedback through a revision tool. It saves drafts locally and does not publish to X. This guide is separate from the original course-assignment `README.md`. Current results and limitations are documented in [REPORT_V1.md](REPORT_V1.md).

## Project files

| File | Purpose |
|---|---|
| `files/AXA.py` | LangGraph ingestion, query, retrieval, generation, and review flow |
| `files/retrieval_server.py` | MCP search and chunk-reading tools |
| `files/run_local_trial.py` | One actual local-model trial with saved traces and outputs |
| `files/AXA_test.py` | Ten ordered offline component/workflow cases |
| `files/tests/` | Additional offline control, retrieval, and evaluator tests |
| `files/AXA_eval.py` | Three attempts per paper, selected-post similarity, pass@3/pass^3 |
| `files/RETRIEVAL.md` | Additional retrieval and configuration details |

## Install the Python environment

The project was tested with Python 3.13.5 on Windows. From the course workspace directory containing `agentic_project_V1`, enter the application's `files` directory:

```powershell
cd .\agentic_project_V1\files
```

All following commands run from that directory. If the virtual environment already exists, reuse it. Otherwise:

```powershell
py -3.13 -m venv .venv
```

Install the project requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Activation is optional because the commands select the interpreter explicitly. In VS Code, use **Python: Select Interpreter** and choose `files/.venv/Scripts/python.exe`.

## Check the source documents

Expected local layout:

```text
files/documents/
  PEPTIC/paper/paper.txt
  PEPTIC/supplementary/*.pdf
  VITAMINS/paper/paper.txt
  VITAMINS/supplementary/*.pdf
  ADROMEDA-SHOCK-2/paper/paper.txt
  ADROMEDA-SHOCK-2/supplementary/*.pdf
  codex_tweets/PEPTIC.md
  codex_tweets/VITAMINS.md
  codex_tweets/ANDROMEDA-SHOCK-2.md
```

The existing directory spelling is `ADROMEDA-SHOCK-2`; CLI selection uses `andromeda`. Generation selects only each study's paper text and available supplementary PDFs. It excludes `tweets/` and `codex_tweets/`. A text-only paper can run without supplements, but this changes the evidence budget and must be reported.

Documents, generated results, and caches are ignored for new Git tracking. A fresh clone may therefore need these files supplied separately. There is no automated corpus-download command in the current application. Use each study's source manifest and the paper DOIs recorded in the report to obtain missing data. Image-only PDFs need OCR before loading. Preserve source provenance and avoid silently substituting a different trial or version.

## Start Ollama and prepare the tested CPU models

Ollama must be installed and running. Open the Ollama app, or keep this command running in a separate terminal:

```powershell
ollama serve
```

If it reports the address is already in use, an existing server may already be running. Confirm connectivity and model inventory with:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
ollama list
```

If Ollama was just installed and is absent from PATH, reopen the terminal or use its executable under `$env:LOCALAPPDATA\Programs\Ollama\ollama.exe`.

For the tested local configuration:

```powershell
ollama pull qwen2.5:7b
ollama pull embeddinggemma
ollama create axa-local -f Modelfile.ollama.cpu
ollama create axa-embed-cpu -f Modelfile.embedding.cpu
```

These aliases use CPU inference because the tested GTX 1050 Ti configuration failed with an unsupported CUDA PTX toolchain. The chat Modelfile sets a 16,384-token context and temperature 0. Downloads are approximately 4.7 GB for chat and 0.6 GB for embeddings, excluding additional local copies/overhead. CPU runs can take several minutes each; each new trial rebuilds its in-memory index and re-embeds the corpus.

## Run one paper and save outputs

```powershell
.\.venv\Scripts\python.exe run_local_trial.py --article peptic --model axa-local --embedding-model axa-embed-cpu --iterations 3 --k 5 --timeout 300 --output results/peptic_trial_1
```

Use `--article vitamins` or `--article andromeda` for the other papers. The runner explicitly configures the local OpenAI-compatible Ollama endpoint at `http://localhost:11434/v1`; it does not need `.env` for the default local run. `--endpoint` changes that destination. The API-key string `ollama` is a local placeholder, not an OpenAI credential.

| Output | Contents |
|---|---|
| `thread.md` | Final readable thread |
| `state.json` | Final graph state, including per-post source IDs and retrieved passages |
| `run.json` | Model/configuration, status, counters, and elapsed time |
| `model_calls.jsonl` | Model and tool events, outputs/errors, available chat-token usage, durations |

Choose a new output directory for each trial. The runner rejects an existing model trace to prevent mixing runs. If generation fails before completion, `run.json` and any trace events are retained; final state/thread files may be absent. A `finished` status means execution completed, not that the thread is factually correct. `complete` is the model's assessment and must be checked against the paper.

## Review and revise

```powershell
.\.venv\Scripts\python.exe run_local_trial.py --article peptic --model axa-local --embedding-model axa-embed-cpu --review --max-revisions 3 --output results/peptic_review_1
```

After automatic drafting, the terminal displays the thread, source IDs, and evidence. Enter **Y** to accept, **N** to supply revision feedback, or **C** to cancel review. A successful revision returns to review. `human_approved` is separate from evidence completeness; accepting an incomplete draft does not change its `complete` flag.

The revision tool uses the existing evidence and does not perform another search. It permits three retries after an initial error. Validation failures add correction instructions identifying the defective fields/citations; connection failures retry the current request. If all four calls fail, the old draft is retained with `stop_reason=revision_error`. Cancellation does not delete output files or prevent the trial runner from saving them. No action posts to X.

## Use AXA directly or test retrieval

Export chunks without making model calls:

```powershell
.\.venv\Scripts\python.exe AXA.py --article peptic --output chunks.json
```

Use the exported snapshot for a BM25-only MCP query, without embeddings or a query-planning model call:

```powershell
.\.venv\Scripts\python.exe retrieval_client.py --keyword-only --query "primary outcome mortality" --k 5
```

The client launches the MCP stdio server automatically; no separate server terminal is needed. The server's stdout is reserved for MCP protocol messages. Diagnostics belong on stderr.

Direct generation through `AXA.py` uses `.env` configuration. If no `.env` exists, you can copy `.env.ollama.example` and edit it. Do not overwrite an existing configuration containing credentials. For the CPU aliases, use:

```dotenv
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
OPENAI_CHAT_MODEL=axa-local
OPENAI_EMBEDDING_MODEL=axa-embed-cpu
LLM_TIMEOUT_SECONDS=300
```

Then run:

```powershell
.\.venv\Scripts\python.exe AXA.py --article peptic --generate --mode hybrid --max-iterations 3 --review
```

`AXA.py` prints generation results and exports the chunk snapshot. It does not save the trial runner's full trace/output bundle; use `run_local_trial.py` for measured experiments.

## Run offline tests

Only the ten ordered evaluation cases:

```powershell
.\.venv\Scripts\python.exe -B -m pytest AXA_test.py -q -p no:cacheprovider
```

All tests, with an optional saved JUnit result:

```powershell
.\.venv\Scripts\python.exe -B -m pytest AXA_test.py tests -q -p no:cacheprovider --junitxml=evaluation_results/offline_results.xml
```

These use scripted model outputs and synthetic embeddings, plus a real local MCP transport test. They do not require Ollama or a hosted model. The suite last completed with 60 passed and one `langchain-community` deprecation warning. Avoiding pytest's cache does not change the assertions. Temporary fixtures use local workspace directories to avoid the shared Windows pytest-temp permission problem.

## Evaluate semantic similarity

Start Ollama first. The evaluator checks server connectivity and required models before launching trials. Use a new output folder for every evaluation.

### Generate and score all three papers

```powershell
.\.venv\Scripts\python.exe AXA_eval.py --mode generate --threshold 0.80 --post-index 1 --iterations 3 --k 5 --trial-timeout 1800 --output evaluation_results/semantic_trial_1
```

This makes **nine real generation runs**: three per paper, without human review or revision. It then scores the selected post from each run. The batch may take tens of minutes on CPU. The trial timeout is a wall-clock cap in seconds; `--timeout` controls individual model/scoring request timeout. Generation uses temperature 0, so repeated attempts can produce identical posts.

### Select existing run folders

```powershell
.\.venv\Scripts\python.exe AXA_eval.py --mode existing --threshold 0.80 --post-index 1 --output evaluation_results/selected_trial_1
```

The evaluator asks for three folders for PEPTIC, three for VITAMINS, and three for ANDROMEDA-SHOCK-2. Each folder is a trial's output directory containing `state.json` or `thread.md`, preferably with `run.json`. Supply each distinct trial once. Blank input counts as a missing/failed attempt. Paths entered interactively are relative to the current working directory.

For noninteractive selection, create a JSON file in `files`, for example `eval_selection.json`:

```json
{
  "peptic": ["results/peptic_1", "results/peptic_2", "results/peptic_3"],
  "vitamins": ["results/vitamins_1", "results/vitamins_2", "results/vitamins_3"],
  "andromeda": ["results/andromeda_1", "results/andromeda_2", "results/andromeda_3"]
}
```

```powershell
.\.venv\Scripts\python.exe AXA_eval.py --mode existing --results-json eval_selection.json --threshold 0.80 --output evaluation_results/manifest_trial_1
```

Manifest paths are relative to the manifest file's directory. Each paper must have exactly three slots; use `null` for missing runs. To select a particular post for a slot, use an object such as `{"folder": "results/peptic_1", "post_index": 2}`. Record the selection rule before looking at similarity scores; do not choose the best-scoring post afterward.

### References and metric definitions

Default references are the single-post files `documents/codex_tweets/PEPTIC.md`, `VITAMINS.md`, and `ANDROMEDA-SHOCK-2.md`. These are Codex-written comparison posts, not authenticated author ground truth. Use `--reference-dir path/to/references` for alternate plain-text posts with the same filenames. Do not point it at a complete multi-post archive without first selecting the intended reference text.

The evaluator embeds reference and selected output using the same embedding model and calculates cosine similarity. A score **at least** the threshold passes. The default 0.80 threshold is provisional; calibrate on separate human-rated examples, then freeze it for comparison.

- **pass@3 per paper:** 1 if at least one of that paper's three attempts passes; otherwise 0.
- **pass^3 per paper:** 1 if all three attempts pass; otherwise 0.
- **Macro metrics:** the mean of each per-paper binary metric across the three papers.

The three papers are separate tasks, not three attempts of one task. Missing, duplicate, wrong-paper, revised, failed, timed-out, or unscorable runs count as failures. Metadata is used to validate paper identity and revision status when available; legacy folders with missing metadata are marked unverified. Similarity does not verify numbers, statistical interpretation, full-thread coverage, or citation support.

The output directory contains `evaluation.json` and `evaluation.md`. In generate mode, `runs/<paper>/attempt_<n>/` also contains the trial artifacts and `console.log`. The JSON report retains exact selected/reference text, hashes, source paths, configuration, scores, errors, timing, and generation metadata. Chat-token events remain in each run's trace; embedding-token counts are unavailable. Selecting a post does not evaluate the rest of its thread.

## Troubleshooting

| Symptom | Check or action |
|---|---|
| Cannot reach model server | Open Ollama or run `ollama serve`; check `http://localhost:11434/api/tags` |
| Required model missing | Check `ollama list`; create both CPU aliases from the supplied Modelfiles |
| CUDA PTX / runner crash | Use `Modelfile.ollama.cpu` and `Modelfile.embedding.cpu` |
| Missing paper/reference | Restore the ignored `documents` data using the layout above |
| PDF has no extractable text | OCR the PDF first; the loader does not perform OCR |
| Output directory already contains a trace | Choose a new directory; preserve the previous experiment |
| Generation failed | Read that trial's `console.log`, `run.json`, and last trace events |
| `finished` but low score | Inspect the selected post and full thread; completion is not a quality guarantee |
| Revised folder rejected by evaluator | Use unrevised trials for this comparison; keep revision experiments separate |

The earlier `semantic_20261107_143255` batch failed because Ollama was stopped. The later `semantic_20261107_143824` batch generated all nine outputs, but none met the 0.80 selected-post threshold. Do not combine the setup failure with that batch's scientific-quality interpretation.

## Reproducibility and submission

Keep model aliases/Modelfiles, source snapshots, prompt files, output selection, thresholds, and trial budgets fixed for comparisons. Reset state between independent runs. Save the full evaluation folder, not only the summary table. Report local tokens and elapsed time; no hosted API charge is incurred by the default local setup, but hardware/electricity are not measured. The saved Codex-reference authoring times are not controlled model inference timings.
