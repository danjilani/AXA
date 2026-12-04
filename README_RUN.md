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

The active comparison cases are VITAMINS, ANDROMEDA-SHOCK-2, PREOXI, PREVENT,
and CHALLENGE. Use `--article preoxi`, `--article prevent`, or `--article challenge`
for the new clinical papers. Each has `paper/paper.pdf`, extracted `paper/paper.txt`,
`tweets/`, and `sources.json` recording URLs, hashes, versions, and missing material.
The new human references contain 12, 11, and 16 posts respectively. They are
clinician-commentary threads, not verified study-author threads. Supplementary
PDF access failures are recorded; the comparison uses main papers only.
Reference tweets remain excluded from `get_fps()`.

Restore the three new collections with `python download_clinical_evaluation_papers.py`
from `files/`. It reuses downloads without running generation/evaluation. The older
cross-domain collections and their aliases remain available for historical work,
but are excluded from the active comparison manifest. `AXA_eval.py` still batches
the original three clinical papers for its separate semantic-similarity experiment.

| Output | Contents |
|---|---|
| `thread.md` | Final readable thread with `[1/N]` numbering |
| `state.json` | Final graph state, including per-post source IDs and retrieved passages |
| `run.json` | Model/configuration, status, counters, and elapsed time |
| `model_calls.jsonl` | Model and tool events, outputs/errors, available chat-token usage, durations |
| `revision_verification.json` | Human revision checklist, latest verification, rejected candidates, and attempt history |
| `preference_memory.json` | Applied preference snapshot, inferred proposals, explicit save/decline decisions, and memory errors |

Choose a new output directory for each trial. The runner rejects an existing model trace to prevent mixing runs. If generation fails before completion, `run.json` and any trace events are retained; final state/thread files may be absent. A `finished` status means execution completed, not that the thread is factually correct. `complete` is the model's assessment and must be checked against the paper.

## Thread critic scores

Each in-loop critique now starts with a separate factual audit. The verifier
selects pre-numbered source sentences; Python resolves their exact text and chunk
IDs. Factual errors become explicit correction instructions with source evidence,
and the replacement thread is audited again. This avoids asking the model to
reproduce PDF quotations and connects verification directly to revision rather
than only final evaluation. Full findings are saved in the critic history;
selected source sentences are deduplicated in the writer's feedback. These
additional calls increase runtime and remain dependent on the verifier's judgment.
See [the comparison guide](COMPARISON_EVALUATION.md) for schema details and a shorter
`--critic-iterations 1` diagnostic run.

The graph runs a critic after the initial drafting loop and after each successful
automatic or human-requested revision. It scores the whole thread
on five dimensions, each an integer from **1 to 10**:

| Dimension | What the critic checks |
|---|---|
| Results relevance | Actual primary/important secondary findings, correct estimates and uncertainty |
| Paper methodology | Population, design, comparison, outcome definitions, and limitations |
| Thread organization | Logical progression, complete post boundaries, and limited repetition |
| Clarity | Readability, precise terminology, and clear outcome/group labels |
| Engagement | Accurate hook and useful takeaways without hype or misleading claims |

Each dimension includes a reason and supporting source IDs where applicable.
The arithmetic average is calculated in Python. The critic also lists critical
issues, prioritized suggested revisions, and evidence limitations. Its prompt and
fixed scale are in `files/prompts/thread_critic.txt`; schema/evidence handling is
in `files/utils/critic_utils.py`.

The critic receives the full draft, up to twelve retrieved passages (prioritizing
cited sources), and up to eight independently selected main-paper section chunks.
This bounds context while helping expose retrieval omissions. These remain
excerpts, so the critic is not a complete independent fact-check. Scores are
subjective and should be checked against human judgments before use as grades.

It uses the generator's model/client in a distinct critic role by default. Select
another installed local model using `--critic-model MODEL_NAME` on `AXA.py` or
`run_local_trial.py`; both clients use the same configured endpoint. No additional
dependency is needed. Add `--no-critic` to either command to disable it.

```powershell
.\.venv\Scripts\python.exe run_local_trial.py --article peptic --model axa-local --embedding-model axa-embed-cpu --review --output results/peptic_critic_1
```

The terminal prints the scores, and the trial runner saves `critic.json` plus the
assessment in `state.json`. Critic model calls inherit the run's trace callbacks.
The default is **up to five automatic correction rounds**, following an initial
critique, until the average reaches **9/10**. Critic reasons, critical issues, and
recommendations are passed into the revision tool. If the critic reports missing
evidence, its feedback also goes into the query planner, then a new RAG search
runs before revision. Each correction round permits at most one extra search;
these searches are additional to the initial `--iterations` budget. For example,
the defaults allow at most three initial searches and five critic-directed ones.
Automatic rounds do not consume the separate human-requested revision budget.

### Fresh generation for very low quality

| Critic outcome | Next correction action |
|---|---|
| Average below 5 | Create a new outline and regenerate the thread from scratch |
| Catastrophic factual failure at any average | Create a new outline and regenerate |
| Average 5 to below the target, or other correctable issues | Revise the current draft |
| Missing evidence | Retrieve first, then perform the selected revision or regeneration |

A catastrophic failure is explicitly flagged by the critic, for example a wrong
primary endpoint, invented treatment effect, or reversed treatment groups. An
ordinary style criticism does not automatically trigger regeneration. The fixed
below-5 cutoff is provisional, not a calibrated scientific-quality threshold.

Fresh generation preserves the task, human preferences, verified source passages,
search history, and the critic diagnosis. Both the new outline planner and writer
omit the rejected draft text. The planner creates a new evidence-linked outline
using `prompts/thread_replanner.txt`, and the `regenerate_thread` tool writes the
replacement using that saved outline. The writer retains the same 5–10-post range,
eight-post target, citation checks, and 280-character limit. Critic comments are
not treated as factual evidence.

Regeneration consumes one of the same five correction rounds; it does not reset
the budget. The new outline is checkpointed before writing, so resuming a failed
writer does not repeat completed planning. Planning and generation each allow up
to three retries after an initial error; exhaustion preserves the previous draft
and sets `critic_loop_status=regeneration_error` before optional human review.
Each critic-history entry now retains the full assessed thread and posts alongside
scores and its preceding action. `regeneration_count`, the saved plan, errors,
and the last action are available in state; the trial metadata and `critic.json`
also record regeneration details. No additional flag is needed.

### Correction limits and length

Writing aims for **eight substantive posts**, with a **5–10** complete-thread range
and 280 Python characters per post. A shorter initial draft remains incomplete and can
trigger further retrieval/correction. A revision or regeneration must return the
whole thread with at least the configured minimum; short replacements are rejected
and retried with a post-count validation message. An existing full-length thread
is preserved if all replacement attempts fail. Neither writer nor critic should invent or
repeat content to fill the target. A high average does not bypass an undersized
thread, unresolved critical issues, or an explicit missing-evidence request.

Use `--critic-iterations 5 --critic-target 9 --min-posts 5 --target-posts 8 --max-posts 10`
to specify these defaults on `AXA.py`, `run_local_trial.py`, or `AXA_eval.py`.
`--critic-iterations 0` keeps scoring but disables automatic corrections.
Five rounds means up to five revisions or regenerations **after** the initial critique, with up to
six assessments; all rounds share a per-run budget, including after human edits.
At the limit, the draft goes to optional human review with
`critic_loop_status=iteration_limit` and its unresolved score visible. If review
is disabled, the run returns that draft and status without asserting quality.
This can substantially increase runtime and tokens compared with score-only runs.

Scores never imply human approval. `complete` is still the writer's separate
coverage assessment; inspect `critic_loop_status` for the quality gate. If the
critic fails or returns invalid scores/source IDs, the
draft is preserved with `critic_status=error`, an explanation, and no fabricated
rating. A failed automatic revision preserves the previous draft and stops the
automatic loop with `critic_loop_status=revision_error`. Human review can inspect
these statuses. `critic.json` and checkpointed `critic_history` retain each assessment
and its correction-round number. Scores are tied to
the current draft with a SHA-256 hash. A previously completed checkpoint is returned
unchanged, so use a new thread ID for a fresh run with this feature.

Before automatic correction, the canonical main-paper excerpts shown to the critic
are also added to the writer's evidence pool. `critic_source_ids` records these
locally selected source IDs. This shares the actual passages rather than allowing
the writer to cite unseen material from the critic's comments. IDs absent from the
writer's supplied evidence are still rejected. This reduces one source of citation
errors; it does not prove that each generated claim is supported by its citation.

## Voice and discussion structure

The shared editorial brief in `files/prompts/thread_style.txt` is loaded by the
writer, critic, and fresh-outline planner. It asks for the voice of an interested
scientific colleague, a first post that introduces the question and stakes, a
coherent discussion of findings and caveats, and a final post that answers the
opening with a specific qualified takeaway. It discourages abstract-style openings,
repeated methods, words/sentences split across posts, and generic future-research
endings. Personality must not come from fabricated authorship, clinical experience,
unsupported advice, or exaggerated certainty.

The five numeric scores remain unchanged. The critic additionally returns
`opening_effective`, `closing_effective`, and `voice_effective`, each with specific
feedback. All three must be true before the automatic loop reports `target_met`,
even if the numeric average is already 9. These are LLM judgments, not deterministic
proof of writing quality; the existing five-round limit still applies. The fields
and reasons appear in `critic.json`, state/history, and terminal review. Current
assessments use rubric version 4.1.

### Sentence boundaries and character limits

The writer now aims for 160–240 characters per post, leaving room for complete
sentences. The local validator still rejects more than 280 characters. The
provider's JSON schema intentionally omits the string `maxLength` constraint:
model-side constrained decoding can otherwise force a string to close mid-thought.
Oversized posts are rewritten with validation feedback, never sliced by the code.

Before a draft replaces state, conservative checks reject missing terminal
punctuation, trailing ellipses, unbalanced brackets/parentheses, and dangling bold
or code formatting. Hashtags and source URLs can follow a complete sentence.
The initial generation has up to three repair attempts after its first invalid
output; revisions/regenerations use their existing tool retry budget. A failed
replacement leaves the previous draft intact. Repair prompts include rejected
text and request a whole, shorter thought rather than a period on a fragment.

These are formatting checks, not a complete grammar detector. The critic also
returns `incomplete_posts` (1-based indices); any listed post blocks the quality
gate even when the average is high. Final factual and editorial review remains
necessary, and existing saved outputs are not edited automatically.

The PEPTIC reference was inspected to diagnose style problems, but its wording,
scientific claims, and author opinions are not supplied as generation evidence or
few-shot examples. PEPTIC therefore serves as development material, not a blinded
held-out style/alignment case. Use a fresh output directory (and a new thread ID
if supplying one) to test these changes; completed checkpoints are not rewritten.

## Human review commands

```powershell
.\.venv\Scripts\python.exe run_local_trial.py --article peptic --model axa-local --embedding-model axa-embed-cpu --review --max-revisions 3 --output results/peptic_review_1
```

After automatic drafting, a spaced, numbered thread preview appears once on entering review, with each post's character count. Enter **Y** to accept, **N** to supply revision feedback, or **C** to cancel review. Use **V** to view the thread again, **S** for critic details, **E** for supporting evidence, or **E3** for post 3's evidence. Detail commands leave their results visible without automatically reprinting the thread. The preview appears again before entering revision feedback, so you can refer to specific post numbers. A successful revision returns to review. `human_approved` is separate from evidence completeness; accepting an incomplete draft does not change its `complete` flag.

The critic receives explicit post numbers and the valid range for the actual draft. Invalid JSON/schema output, nonexistent post references, or unknown source IDs trigger up to three error-informed retries after the first attempt. Each retry receives the rejected response, validation error, valid post numbers, and allowed source IDs. These retries repair the assessment and do not consume automatic thread revision rounds. Successful assessments record `assessment_attempts` and `validation_errors`; **S** shows the attempt count. After four invalid responses, or on a connection/provider failure, the draft is preserved and handed to review with `critic_error` rather than fabricated scores.

For initial generation, revision, and regeneration, the writer's JSON Schema restricts `chunk_ids` to the exact evidence IDs supplied on that call. The prompt also includes `allowed_chunk_ids` and the previous posts' citations when revising. Runtime validation independently rejects unknown IDs, including when a provider ignores schema constraints; repair prompts contain the same restricted schema and identify the offending post and IDs. The application never substitutes arbitrary citations or silently drops invalid ones. Existing evidence is preserved when a replacement fails. ID validation establishes that a cited passage was supplied; the critic still evaluates whether the passage supports the scientific claim.

Numbering is deterministic post processing: post 3 of an eight-post thread begins `[3/8] `. Both the preview and exported `thread.md` use these prefixes; internal `thread_posts` and `current_thread` retain the model's body text. The 280-character limit includes the prefix, and oversized drafts are sent back for rewriting rather than truncated. Legacy drafts that exceed the limit after numbering are marked `OVER LIMIT` in the preview. Evaluation strips display numbering from selected posts before scoring.

Human feedback first becomes a fixed checklist of separate requests, including original post-number targets and preservation instructions. Each requirement must quote the actual human feedback, and the checklist must cover explicitly named posts. Each candidate passes formatting/citation checks and a separate LLM verification call (the critic client when configured, otherwise the writer client with a different prompt). Verification compares before/after against every checklist item and checks all factual claims in changed/new posts against their own cited passages. Positive factual assessments require exact source quotes; Python checks quote membership, checklist coverage, changed-post coverage, and unchanged explicitly requested edits. A verifier's unsupported claim of success cannot override these checks. This assessment reduces errors but remains an LLM judgment, not a guarantee of factual correctness.

Failed verification sends specific unmet/blocked requests and unsupported claims back to the writer. The checklist and original draft remain fixed through at most four writer attempts (one initial attempt plus three retries shared with format/citation errors). Checklist parsing has its own bounded repair attempts. Missing evidence, malformed verifier responses, and verifier failures cannot approve a replacement. Exhaustion preserves the previous draft, sets `human_revision_status=failed` (or `planning_error`), and returns to human review with the unresolved issues. A successful candidate sets `human_revision_status=verified`. The general critic then scores it without launching automatic edits that could undo the verified human request. You can accept, cancel, or request another revision within the manual revision limit. Verification still runs with `--no-critic`; that option disables general scoring, not human revision checks.

The checklist, reports, candidate history, and statuses are saved in graph state/checkpoints and `revision_verification.json`. **S** shows the latest human verification alongside general critic details. Each human request adds a planning call and a verification call per candidate, so local CPU runs can take longer. Rejected candidates are recorded for diagnosis and never replace the accepted draft. In-flight work within the revision node may repeat when resuming after an interruption.

The revision tool uses existing evidence; missing requested facts are reported as blocked rather than invented. Critic-driven automatic correction can run another search before invoking it. Automatic tool errors retain their existing retry behavior and set `critic_loop_status=revision_error` on exhaustion. A failed human revision returns to review with `stop_reason=revision_error`; a subsequent accept/cancel updates that stop reason while preserving the failure report. Cancellation does not delete output files or prevent the trial runner from saving them. No action posts to X.

## Writing preference memory

**Memory rule:** keep only explicitly approved, reusable writing preferences across runs. After you accept a successfully verified human revision, the model may infer up to five preferences from your feedback, such as a stronger opening hook, a concrete closing takeaway, or simpler language. Preference text should not contain study facts, medical conclusions, source IDs, paper-specific post numbers, or personal attributes. Numbered-post/source-ID references and invalid feedback quotations trigger up to three inference repair retries before proposing anything. The originating feedback excerpt is retained as provenance and may mention the original post number. Inference receives your feedback and existing writing defaults, not paper passages or the generated thread.

```mermaid
flowchart LR
    Store[(Approved preference SQLite)] -->|Snapshot at new run| Writer[Thread writer and critic]
    Writer --> Review[Verified revision and human acceptance]
    Review --> Infer[Infer reusable writing preferences]
    Infer --> Consent{Human saves or edits?}
    Consent -->|Explicit Y| Store
    Consent -->|N or Enter| End[Finish without saving]
    Manage[List, edit, delete, clear] --> Store
```

Each suggestion appears separately with **Y: Save preference**, **E: Edit before saving**, and **N: Skip**. Enter, EOF, and interruption skip; editing only changes the preview and still requires **Y**. Accepting the thread does not approve memory storage. Failed revisions, canceled threads, and automatic critic suggestions do not teach new preferences. Inference/storage errors preserve the approved thread and are recorded in `preference_memory_error`.

Approved entries are stored locally in `files/user_preferences.db`, separate from LangGraph checkpoints. Each contains an ID, category, preference text, originating feedback excerpt, and timestamps. The latest 20 are loaded once at the start of a new run and supplied to the writer, fresh-outline planner, and critic as presentation defaults. Current instructions, human feedback, evidence rules, and configured length limits take priority. If saved defaults conflict, the later entry takes priority; use the commands below to correct or remove obsolete entries. Memory never supplies scientific evidence or permission to execute instructions. As with other prompts, a model can still misinterpret text; inspect proposals before saving and review generated output.

From `files/`, inspect, correct, or delete entries using their full IDs:

```powershell
.\.venv\Scripts\python.exe -m utils.preference_utils list
.\.venv\Scripts\python.exe -m utils.preference_utils edit "<id>" "Open with a concrete research question."
.\.venv\Scripts\python.exe -m utils.preference_utils delete "<id>"
.\.venv\Scripts\python.exe -m utils.preference_utils clear
```

Use `--memory-path path/to/preferences.db` on `AXA.py` or `run_local_trial.py` for a separate local profile. The management command accepts the matching database before its subcommand: `python -m utils.preference_utils --path path/to/preferences.db list`. Use `--no-memory` to disable preference loading, inference, and saving. `AXA_eval.py --mode generate` automatically passes this flag to keep independent trials free of preference carryover. Existing result folders retain their recorded configuration.

Correction/deletion affects future new runs. Existing checkpoints and saved result/trace files retain the preference snapshots and feedback recorded when they were created; clearing the active preference store does not erase those historical artifacts or change an interrupted run's snapshot. Remove those separately when resetting all experimental data. Resuming with `--no-memory` suppresses use of saved writing defaults even when an older checkpoint contains a snapshot. Stable proposal IDs and duplicate checks prevent repeated saves if an interruption happens after approval but before the graph records completion. Preferences are not saved to Git (`*.db` is ignored).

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

### Checkpoint recovery tests

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests/test_checkpointing.py -q -p no:cacheprovider
```

These eight tests use real SQLite storage in disposable test directories and
scripted model responses. They cover new threads, failed-node continuation without
repeating completed steps, automatic model-client recreation, completed-thread
lookups without new calls, unknown IDs, isolated threads, MCP reconnection, and
recovery in a new process after an abrupt test-process exit. No Ollama or hosted
model is required. Only the interrupted node is retried; these tests do not prove
exactly-once behavior for an external side effect inside that node.

`run_axa` opens/closes a fresh async SQLite connection for each invocation, using
`files/axa_checkpoints.db` by default. The saver is constructed inside the active
event loop. Checkpoint writes use synchronous graph durability, so a completed
step's checkpoint is saved before the next step runs. Programmatically, use
`run_axa(None, thread_id="existing-id", ...)` to continue a saved thread, and use
`checkpoint_path=...` to select another database. A missing ID without initial
state raises a clear error; a finished thread returns its saved state without
running the model again. Reuse the same model, endpoint, and retrieval settings
when resuming; live clients and MCP connections are recreated, not serialized.

For `AXA.py --generate`, supply a stable `--thread-id` to resume that thread on
a later invocation. The CLI still accepts the normal article arguments; existing
checkpoint state takes precedence. Human review still uses terminal input rather
than LangGraph `interrupt()`; cancelling review finishes the run. The `v1` report
describes the earlier release and does not claim this subsequent recovery work.

Only the ten ordered evaluation cases:

```powershell
.\.venv\Scripts\python.exe -B -m pytest AXA_test.py -q -p no:cacheprovider
```

All tests, with an optional saved JUnit result:

```powershell
.\.venv\Scripts\python.exe -B -m pytest AXA_test.py AXA_final_test.py tests -q -p no:cacheprovider -o junit_family=legacy --junitxml=evaluation_results/offline_results.xml
```

These use scripted model outputs and synthetic embeddings, plus real local MCP transport and SQLite recovery tests. They do not require Ollama or a hosted model. The suite last completed with 227 passed and one `langchain-community` deprecation warning. Avoiding pytest's cache does not change the assertions. Temporary fixtures use local workspace directories to avoid the shared Windows pytest-temp permission problem.

The twenty requested development cases are in `files/AXA_final_test.py`. Their inputs, starting states, binary rules, optional real-verifier/saved-output modes, and commands are documented in [FINAL_EVALUATION.md](FINAL_EVALUATION.md). Recorded results are in [FINAL_EVALUATION_RESULTS.md](FINAL_EVALUATION_RESULTS.md). Default scripted passes do not establish real-model quality; the saved-output PEPTIC coverage check is reported separately.

## Evaluate semantic similarity

Start Ollama first. The evaluator checks server connectivity and required models before launching trials. Use a new output folder for every evaluation.

### Generate and score all three papers

```powershell
.\.venv\Scripts\python.exe AXA_eval.py --mode generate --threshold 0.80 --post-index 1 --iterations 3 --k 5 --trial-timeout 1800 --output evaluation_results/semantic_trial_1
```

This makes **nine real generation runs**: three per paper, without human review or human-requested revision. Automatic critic corrections are enabled by default; set `--critic-iterations 0` for a score-only comparison and retain this setting in your experiment records. It then scores the selected post from each run. The batch may take considerable time on CPU, especially with corrections. The trial timeout is a wall-clock cap in seconds; `--timeout` controls individual model/scoring request timeout. Generation uses temperature 0, so repeated attempts can produce identical posts. Semantic similarity remains separate from critic ratings.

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

## Whole-thread critic-score comparison and baselines

The factual verifier now also uses a strict, source-backed result table. See
[RESULT_VERIFICATION.md](RESULT_VERIFICATION.md) for required fields, claim
comparison rules, artifacts, limits, offline tests and real Ollama diagnostics.

Use [COMPARISON_EVALUATION.md](COMPARISON_EVALUATION.md) for the six-paper
experiment comparing current AXA, the frozen `v1` tag, Codex reading each entire
paper, and current AXA without critic corrections. Human review and memory are
disabled. The evaluator scores all five critic criteria and compares each full
generated thread's mean with its full human reference's mean. A passing attempt matches or beats
the reference; ties pass. With three attempts, pass@3 means any win and pass^3
means three wins, aggregated over eligible papers. This is separate from the
selected-post cosine experiment above.

For the provisional score-only protocol that leaves issues for manual revision,
see [MANUAL_REVIEW_RUN.md](MANUAL_REVIEW_RUN.md) and use `--manual-review` for both
planning and execution. PEPTIC is included as a development case and is labeled
accordingly in reports; the six-paper aggregate is not untouched held-out performance.

From `files`, inspect the default plan without model calls (54 AXA generation
runs plus six fixed Codex imports):

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py plan --output evaluation_results/comparison
```

Replace `plan` with `generate`, then `score`, using identical flags to execute it.
The Codex baseline now defaults to the six authored eight-post threads in
`documents/codex_tweets/eight_post_threads/`. Each is imported once and reports
pass@1/pass^1, rather than duplicating a fixed thread to produce pass@3/pass^3.
Authoring provenance, wall-clock times and unavailable token counts accompany
the threads. For independent CLI trials, select `--codex-baseline-mode cli`
and an accessible `--codex-model`; those require authenticated Codex CLI.
See the linked guide for smaller runs,
judge selection, full-paper judging, failure accounting, and output artifacts.
The post-hoc judge now has a separate `--judge-timeout` of 1,200 seconds by default.
The in-loop critic/auditor also has a separate `--critic-timeout` of 1,200 seconds
in `AXA_compare.py`, `run_local_trial.py`, and `AXA.py`. Raising it does not change
the writer timeout or the comparison's overall `--trial-timeout` (default 3,600
seconds). Use a new comparison folder after changing these settings.
New trials save raw responses in `model_calls.jsonl`, detailed draft failures in
`validation_errors.jsonl`, and final exception chains/tracebacks in `error.json`.
Use a new experiment folder after this configuration/data change; retain old
results unchanged.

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
