# AXA first version report

Daniel Jilani  
EE 599 Fall 2026  
November 7 2026

## Project plan

**Title and intended user.** AXA is an academic paper to X thread assistant for researchers and scientifically literate readers. It drafts a concise explanation of a clinical trial using the paper and available supplements. The user can inspect supporting passages and request revisions before accepting the draft. It does not publish to X or provide patient-specific treatment advice.

**Task and scope.** The first version supports three local JAMA trial collections: PEPTIC, VITAMINS, and ANDROMEDA-SHOCK-2. The agent chooses searches based on its draft and evidence gaps, retrieves passages, and revises the thread. Each draft contains one to eight posts, each limited to 280 Python characters, with source chunk IDs stored separately. The current character check is not X's weighted character-count algorithm.

**Tools and workflow.** LangGraph manages explicit state and bounded retrieval/drafting rounds. `search_paper` is connected through an MCP server and combines BM25 keyword search with a semantic search. A local LangChain `revise_thread` tool applies human feedback using the retrieved evidence. The model chooses search queries and generates thread posts; graph logic invokes the tools and controls routing.

**Baseline and evaluation.** Three assistant-written single posts provide initial comparison references. An embedding evaluator scores a preselected output post against its corresponding reference, with three attempts per paper and a provisional cosine threshold of 0.80. It reports observed pass@3, pass^3, and macro averages. Ten offline cases check the workflow, while actual local-model runs measure output behavior. A reproducible fixed-workflow baseline with the same model and output budget remains necessary for a controlled comparison.

**Current conclusion.** The implementation runs locally and passes its offline checks, but its drafts are not yet consistently faithful or complete. The next change should introduce evidence-based quality assessment before human review, followed by bounded correction and targeted retrieval. The plan above is intended as the short first-version project plan; the supporting material follows separately below.

## Implemented architecture

The tested local configuration uses Qwen2.5 7B through the `axa-local` Ollama alias and EmbeddingGemma through `axa-embed-cpu`. Both aliases disable GPU inference on the tested machine. The CPU configuration was selected after a CUDA toolchain failure on the GTX 1050 Ti. Python 3.13.5 is the project interpreter.

```mermaid
flowchart TD
    User[User] <--> CLI[Terminal interface]
    CLI --> Load[Load normalize and chunk selected paper and supplements]
    Load --> State[LangGraph state]
    State --> Plan[Generate next evidence query]
    Plan -->|search_paper call| MCP[MCP retrieval server]
    Load -->|Chunk snapshot| MCP
    MCP <--> Index[BM25 and in memory vector index]
    MCP -->|Canonical passages and source IDs| Evidence[Accumulate evidence in state]
    Evidence --> Draft[Generate and validate draft]
    Draft --> Gate{Complete no evidence or iteration limit}
    Gate -->|Need evidence within budget| Plan
    Gate -->|Stop automatic loop| Review{Optional human review}
    Review -->|Accept cancel or review disabled| Output[Return draft and status]
    Review -->|Request changes within revision budget| Feedback[Collect feedback]
    Feedback --> Revise[Local revise_thread tool]
    Revise -->|Validated revision| Review
    Revise -->|Validation error and retries remain| Correct[Supply validation issues to next attempt]
    Correct --> Revise
    Revise -->|Retry budget exhausted| Output
    Chat[Ollama chat model] <--> Plan
    Chat <--> Draft
    Chat <--> Revise
    Embed[Ollama embedding model] <--> Index
    CLI --> Trace[Trial runner saves model and tool traces]
    Output --> Saved[Thread final state run metadata]
```

The graph state includes selected files, source chunks, accumulated evidence, query history, current draft, completion status, human feedback, and iteration/revision counters. Live model clients and the MCP session are held outside state. The default automatic budget is three retrieval/drafting rounds. Human review is enabled with `--review`; up to three requested revisions are allowed by default. Each requested revision permits one initial tool attempt and three retries. Validation errors supply the next attempt with field errors or invalid citation IDs, the failed output when available, allowed source IDs, and the output schema. Operational failures retry without inventing correction instructions. An exhausted revision preserves the previous draft and returns an error status.

The trial runner records chat prompts, outputs, reported token usage, tool arguments/results/errors, and durations. It writes `thread.md`, `state.json`, `run.json`, and `model_calls.jsonl`. A saved final state is not yet a durable LangGraph checkpoint or interruption/resume implementation. Initial planning, retrieval, or drafting errors can terminate a run before final state is saved.

## Data and comparison references

Generation reads each trial's `paper/paper.txt` and available supplementary PDFs. Source paths are selected explicitly; archived reference tweets and `codex_tweets` are excluded from retrieval. The directory for ANDROMEDA-SHOCK-2 retains the existing spelling `ADROMEDA-SHOCK-2`.

The long-term evaluation goal is agreement with important points emphasized in author-written threads. That goal has not yet been fully measured. The current cosine evaluation instead uses the three Codex-written single posts in `files/documents/codex_tweets`. They are comparison references, not verified ground truth. The archived PEPTIC thread is associated with corresponding author Paul Young; the VITAMINS thread is by independent commentator Jeremy Faust; trial-author status for the archived ANDROMEDA-SHOCK-2 thread has not been verified. These distinctions must be retained in any author-alignment benchmark.

The saved Codex examples used direct paper excerpts rather than the AXA retrieval loop. Their exact model identifier, sampling settings, and per-paper token usage were unavailable. Their measured authoring wall-clock times were 14.672 seconds for PEPTIC, 9.679 seconds for VITAMINS, and 8.753 seconds for ANDROMEDA-SHOCK-2. Those times include source inspection, reasoning, and tool/file overhead and are not comparable to isolated Ollama inference latency. They provide qualitative reference outputs rather than a controlled latency or capability baseline.

## Evaluation method and results

### Offline workflow cases

`files/AXA_test.py` defines ten cases with inputs, starting conditions, and binary PASS rules in the test docstrings.

| Case | Behavior checked | PASS rule summary |
|---|---|---|
| 01 | Document loading and cleaning | TXT/HTML produce expected clean text and preserve clinical numbers |
| 02 | Invalid or missing documents | Missing files and unsupported types fail clearly; blank PDF requests OCR |
| 03 | Chunking | Text bodies stay within size limits, preserve words, and receive stable IDs |
| 04 | Thread schema | Valid drafts pass; oversized posts, missing citations, and invalid fields fail |
| 05 | Ingestion and source isolation | IDs are unique, state is not mutated, reference tweets stay excluded |
| 06 | Retrieval modes | Keyword, semantic, and hybrid searches return the expected synthetic source |
| 07 | MCP integration | Real local stdio tools return evidence and signal unknown-source errors |
| 08 | Graph limits and absent evidence | Incomplete generation stops at its budget; empty evidence produces no invented draft |
| 09 | Revision correction and failures | Invalid citations receive corrective feedback; persistent errors stop after four calls |
| 10 | Human feedback | Feedback changes the draft, returns it for review, and keeps acceptance separate from completeness |

The combined suite completed with **60 passed and one dependency deprecation warning** on November 7, using `python -B -m pytest AXA_test.py tests -q -p no:cacheprovider`. The ten cases use scripted model responses and synthetic embeddings; MCP transport is real. These results establish control behavior, not actual-model factual quality. The required broader application cases, including unclear user requests, still need to be expanded and evaluated with a real model.

### Actual local model evaluation

The completed batch is `files/evaluation_results/semantic_20261107_143824`. It contains nine unrevised runs: three per paper, temperature 0, hybrid top five retrieval, and at most three drafting rounds. The evaluator embeds the first post of each final thread and the matching Codex reference using `axa-embed-cpu`, then calculates cosine similarity. An attempt passes when similarity is at least 0.80. This threshold is provisional and has not been calibrated against human judgments.

| Paper | Attempt 1 | Attempt 2 | Attempt 3 | pass@3 | pass^3 | Mean generation seconds |
|---|---:|---:|---:|---:|---:|---:|
| PEPTIC | 0.7800 | 0.7800 | 0.7800 | 0 | 0 | 230.2 |
| VITAMINS | 0.5589 | 0.5589 | 0.5589 | 0 | 0 | 119.2 |
| ANDROMEDA-SHOCK-2 | 0.5932 | 0.7439 | 0.7436 | 0 | 0 | 369.3 |

For each paper, pass@3 is one if any of its three attempts passes, and pass^3 is one only if all three pass. Both macro averages are **0.000** across the three papers. These are observed any/all outcomes for one three-trial batch, not statistical confidence estimates. The three papers are not treated as the three attempts of a single task.

The generation traces contain **48 completed chat calls**, reporting **84,057 input tokens and 8,568 output tokens**, or **92,625 total chat tokens**. Summed generation time was **2,156.1 seconds**; the evaluation reported **2,175.3 seconds**, including scoring overhead. Embedding token usage was not available through the adapter. Local inference incurred no hosted model API charge; hardware, electricity, setup, and download costs are excluded. Warm caches and model reuse may affect timing, so these are not controlled cold-start benchmarks.

None of the nine similarity attempts passed, but that does not establish that every full thread is wholly incorrect. For example, the first VITAMINS post describes the endpoint while its second post supplies the numerical result. A single opening post and a results-focused reference can therefore receive low similarity despite useful content elsewhere. Conversely, thematic similarity can remain fairly high for a post that names the wrong primary endpoint. Threshold calibration, factual checks, and matched post/thread output budgets are needed before treating similarity as a quality grade. Temperature 0 and identical selected posts also limit the strength of reliability conclusions from repeated runs.

## Failure analysis

### Missing results despite declared completion

The earlier PEPTIC run in `files/results/peptic_ollama_hybrid_2026-11-03_cpu_retry` retrieved seven supplementary passages and one main-paper passage. Its searches emphasized a prespecified primary outcome and sample-size methods. The draft omitted the main mortality result, the secondary bleeding result, and medication crossover, while returning `complete=true`. The paper reports hospital mortality of 18.3% versus 17.5% with P=.054 and identifies crossover as an interpretive limitation. Existing source IDs did not guarantee that the task's important points were covered. See the [local PEPTIC abstract and results](files/documents/PEPTIC/paper/paper.txt) and [published article](https://doi.org/10.1001/jama.2019.22190).

This behavior persists in the newer batch. PEPTIC attempt 1 again declares completion while discussing power assumptions rather than the observed main result. Its first post even ends mid-phrase, showing that meeting a numerical character limit does not guarantee readable prose. The proposed correction is a primary-results evidence checklist, source-aware query selection, and a separate quality gate. No measured before/after improvement in scientific coverage is claimed yet.

### Incorrect primary endpoint and unsupported benefit

In the newer batch, ANDROMEDA-SHOCK-2 attempt 2 describes 28-day mortality alone as the primary endpoint and reports a hazard ratio of 0.78 as a significant mortality benefit. The paper's abstract instead identifies a hierarchical composite of mortality, duration of vital support, and hospital stay, with a win ratio of 1.16 and 95% CI 1.02–1.33. Its stated main driver is shorter vital support. The generated claim is therefore an unacceptable representation of the primary finding; valid output schema and source IDs did not catch it. This run stops at the iteration limit rather than establishing a reliable final result. See the [local abstract and primary outcome](files/documents/ADROMEDA-SHOCK-2/paper/paper.txt) and [published article](https://doi.org/10.1001/jama.2025.20402).

The planned response is to verify endpoint identity, effect-measure type, numeric estimates, and uncertainty against the paper before accepting a draft. A full-thread judge should also identify repetition and unsupported limitations. This is a quality failure even though the selected first post's cosine score is 0.7439.

## Improvement plan

### Add an LLM quality judge before human review

The first proposed change is an explicit judge node after schema/citation validation and before human review. It will assess the full thread rather than only the opening post, rate each post, and recommend concrete revisions. The judge will receive the task, draft, source IDs, retrieved passages, and independently selected main-paper abstract/results passages. Giving it the main result independently is important: a judge restricted to the same incomplete retrieval as the writer may repeat the writer's blind spots.

The judge will return structured scores, source-backed defects, missing evidence, and one routing recommendation: proceed to human review, revise wording/claims, retrieve more evidence, or stop as unreliable. A proposed fixed rubric uses five dimensions scored 0–4: factual and numerical fidelity, coverage of key findings, claim-to-source support, preservation of uncertainty, and clarity/nonredundancy. Scores mean 0 unacceptable, 1 major defects, 2 partial, 3 adequate, and 4 strong. The total is out of 20; per-post ratings use the applicable dimensions and name the affected post and source. Proposed acceptance is at least 16/20, at least 3/4 on fidelity, coverage, and source support, and no critical factual error. This is a proposed rule to freeze before testing, not an implemented or validated result.

A critical error—such as changing the primary endpoint, reversing treatment groups, inventing a significant benefit, or presenting an unsupported number—will block an automatic quality pass regardless of the average score. Missing evidence will route to retrieval; supported but poorly expressed content will route to `revise_thread`. The judge must identify the actual passage supporting each correction, rather than replacing one invented statement with another. Its rating and recommendations will be shown to the human reviewer and will never constitute permission to publish.

The judge/correction loop should have a separate limit, initially two correction rounds, followed by human review with an explicit unresolved-issues flag. Store its prompt, rubric, scores, cited evidence, decisions, tokens, and elapsed time in the trace. LLM judgments are fallible and can exhibit bias, so at least five judgments must be checked manually and disagreements reported before relying on the grader. Where practical, test a separate or stronger judge model and mask generator identity. This design is informed by the primary study of LLM judging, which discusses agreement with human preferences and judge limitations. [Zheng et al.](https://arxiv.org/abs/2306.05685)

### Use bounded ReAct style replanning for catastrophic content failure

A fallback planner should be considered when the judge detects a wrong primary endpoint, a fabricated treatment effect, repeated searches yielding no new evidence, or premature completion without primary results. The initial plan would specify the intended posts and required evidence slots: population, design/comparison, primary endpoint, observed effect and uncertainty, secondary findings, and limitations. After each search, the planner would update which slots are supported and choose the next action from the remaining gaps.

ReAct provides a basis for interleaving planning and external actions rather than issuing a fixed sequence of searches. For AXA, a concise structured decision can state the evidence gap, selected tool/query, expected evidence, and a brief observation after retrieval. Chain-of-thought-style deliberation can be used internally to improve planning, while saved traces contain concise decisions and evidence summaries rather than requiring a verbatim internal reasoning transcript. Neither approach should be assumed to improve performance without measurement. [Yao et al.](https://arxiv.org/abs/2210.03629)

On a catastrophic content failure, invalidate the unsupported claims, return to the evidence checklist, target the main abstract/results first, and regenerate from supported facts. Limit this fallback to a small fixed action budget and stop for human assistance if it cannot recover. A disconnected server, unreadable image-only PDF, or missing source is an operational/data failure: additional reasoning cannot repair it. Those cases require connectivity checks, OCR, or a clear request for missing data.

### Test the changes before keeping them

Compare the current workflow, judge-assisted revision, and judge-plus-replanning variants on the same cases, reference sources, model settings, output budget, and trial budget. Keep at least five final cases out of prompt tuning, expand to at least twenty final cases, and run three attempts per case. Compare factual/coverage PASS rules, pass@3, pass^3, human agreement, tokens, time, and any regressions. Keep original failure traces and report tasks that remain unchanged or get worse. A controlled fixed-retrieval/single-generation baseline still needs to be run; the existing Codex examples should not be presented as that experiment.

Persistent checkpoints, interruption recovery, and an explicit editable/deletable cross-run memory rule are additional final-version work. The current state export and installed checkpoint package do not implement these behaviors by themselves.

## Human control and access boundaries

AXA reads selected local paper/supplement files and writes local generated artifacts. It can call the configured chat/embedding endpoint and starts a local MCP subprocess. The default trial/evaluation commands use local Ollama; an explicitly configured remote endpoint would receive the supplied text. No X account or publishing capability is connected. Human acceptance is an editorial decision; cancellation does not delete outputs, and the trial runner still saves the resulting draft/status. Future publishing, source modification, or paid external actions must be explicitly gated before execution.

Prompts treat retrieved passages and current drafts as data and prohibit following embedded instructions. This is a prompt-level defense, not a guarantee against prompt injection. Other risks include incorrect clinical interpretation, unsupported numbers, judge errors, hidden source omissions, and exposure of source text through logs. Keep reference material out of generation and do not put credentials in traces. The default `.gitignore` excludes source documents and generated results from new tracking, so submission evidence and source availability must be checked explicitly.

## Comparison with sample projects

The implementation uses LangGraph state/routing, LangChain model/retrieval abstractions, and the MCP SDK/FastMCP server. The course README links research-agent and agentic-RAG examples as architectural context.

The application-specific contribution is the paper-to-thread task, main/supplement source IDs, exclusion of reference tweets from retrieval, iterative query planning, hybrid MCP retrieval, structured post validation, optional human feedback through a revision tool, error-informed correction, and a three-attempt similarity evaluator. These behaviors live primarily in `files/AXA.py`, `files/retrieval_server.py`, `files/utils/retrieval_utils.py`, `files/AXA_test.py`, and `files/AXA_eval.py`.

Framework and course example references: [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview), [MCP architecture](https://modelcontextprotocol.io/docs/learn/architecture), and the course-linked [Hugging Face agentic RAG example](https://huggingface.co/docs/smolagents/examples/rag). These links identify context and dependencies, not a claim of sample-code reuse.

## Verification note

- **Models used:** local Qwen2.5 7B through `axa-local` and EmbeddingGemma through `axa-embed-cpu`; Codex assisted development and wrote the separate reference posts.
- **How the work was tested:** sixty offline tests passed; nine actual unrevised local-model attempts were evaluated across three papers, with prompts, outputs, source state, and available usage saved in traces.
- **Known failure or limitation:** all nine selected-post similarities were below the provisional 0.80 cutoff; manual review also found omitted primary results and an incorrect mortality-benefit claim. The quality judge, fallback replanning, controlled baseline comparison, checkpoint recovery, and memory policy remain future work.

## Supporting materials and submission status

Run/setup/evaluation instructions are in [README_RUN.md](README_RUN.md). The implementation flowchart is [the supplied PNG](files/JilaniDaniel_EE599-F26_AgenticFlowchart.png); the Mermaid diagram above reflects the current routing more closely. Offline cases are in [AXA_test.py](files/AXA_test.py). Actual scores and detailed traces are in [the completed batch](files/evaluation_results/semantic_20261107_143824/evaluation.json), with an [evaluation summary](files/evaluation_results/semantic_20261107_143824/evaluation.md). The earlier [PEPTIC review](files/results/peptic_ollama_hybrid_2026-11-03_cpu_retry/REVIEW.md) preserves the initial coverage failure.