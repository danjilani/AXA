# AXA: Evidence-linked research threads

Daniel Jilani | EE 599 | Final report | December 9, 2026

## 1. Task and implemented system

AXA helps researchers and scientifically literate readers turn an academic paper into a readable X thread, inspect the supporting evidence, and request changes before accepting the output. The target is eight substantive posts within a five-to-ten-post range. Each numbered post must fit 280 characters. The application only prepares local drafts and has no X account or publishing capability. Its central challenge is preserving scientific meaning while selecting and compressing results, methods, and limitations into a short narrative.

The Python 3.13.5 application uses a LangGraph state machine [1]. It loads papers and supplements, normalizes text, and chunks documents with source IDs. A planner selects the next retrieval query from the task, current thread, and evidence gaps. A local MCP server [2] exposes keyword, semantic, and hybrid search, combining BM25 and an in-memory embedding index.

![AXA report architecture](files/diagrams/AXA_Report_Architecture.svg)

*Figure 1. Core workflow. The optional automatic critic loop can revise, retrieve again, or regenerate; the reported comparison disables automatic critic corrections. The full architecture is supplied separately.*

The writer returns structured posts with source IDs. Deterministic checks validate schema, citation membership, numbering-aware length, and conservative sentence-boundary rules. The revisor receives the rejected output and specific errors, with at most three retries after the initial attempt. A critic scores relevance of results, methodology, organization, clarity, and engagement from 1 to 10. The normal application supports up to five correction rounds below an average of 9, and fresh planning/regeneration below 5 or on catastrophic findings. These metrics only guide LLM behavior and thread quality, they do not enforce factual correctness.

Human feedback invokes a revision tool, followed by a checklist-based verification loop. Failed candidates preserve the preceding draft. SQLite checkpoints retain graph state by thread ID; resumed runs recreate model clients and MCP sessions rather than serializing live connections. Separate preference memory can infer tone, structure, detail, audience, or formatting preferences after a verified, accepted revision. Saving requires an additional explicit approval; preferences can be listed, edited, or deleted.

AXA supports both CLI and web-based interfaces. Here, a user can select the paper to be read, inspect evidence, comment revisions, adjust settings, recover checkpoints, and save user preferences.

## Comparison with sample projects

AXA uses LangGraph orchestration [1], LangChain integrations, and the MCP SDK [2]. The Hugging Face agentic-RAG example [3] provides conceptual context for iterative retrieval. The paper Aletheia provided a reference for the post-generation, critic, and revision loop [4]. Novel application-specific contributions include the paper-to-thread task and evaluation against human-written X posts of the real papers. Main implementation files are `files/AXA.py`, `files/retrieval_server.py`, `files/utils/`, `files/axa_web.py`, and `files/AXA_compare.py`.

<!-- PAGEBREAK -->

## 2. Evaluation design and results

The saved comparison covers PEPTIC [5,11], VITAMINS [6,12], ANDROMEDA-SHOCK-2 [7,13], PREOXI [8,14], PREVENT [9,15], and CHALLENGE [10,16]. These works were accompanied by real X threads written about them by their author's or independent editors. The PEPTIC paper was used as a developmental case, other papers were held out for evaluation. Some of the papers may have been used for debugging paper-specific issues.

Three attempts per paper compare AXA Final, the frozen `v1` implementation, and current AXA without its in-loop critic. A fixed Codex baseline reads each complete main paper and supplies one authored eight-post thread per paper (K=1). Token useage was not available for Codex.

The local chat and judge alias is `axa-local`; repository Modelfiles specify Qwen2.5 7B with a 16,384-token context. The saved plan uses `axa-embed-cpu`, hybrid retrieval, K=5 chunks per search, and three retrieval rounds. Each reference/candidate receives a separate post-hoc assessment using the same deterministic paper excerpts, capped at 32,000 characters. The judge uses the same model alias as the writer, so it is a separate assessment call, not independent model corroboration.

The completed run uses provisional manual-review mode: automatic critic corrections and independent factual verification are deferred, and human review/memory are disabled. Relevance and methodology are capped at 5; the five-criterion mean has an effective ceiling of 8 despite the underlying 1-to-10 rubric. A trial passes when its unrounded mean is at least the reference mean. The rule was changed after inspecting results to include ties, and saved reports were recalculated without new judging. Observed pass@K means any attempt passes; pass^K means every attempt passes. Generation failures count as failures; judge errors are unscorable.

| Thread quality | Human<br>[6/6] | AXA Final<br>with critic [5/6] | AXA Final<br>without critic [5/6] | AXA V1<br>[4/6] | Codex<br>[6/6] |
|---|---:|---:|---:|---:|---:|
| Results | 4.83 | **5.00** | **5.00** | **5.00** | **5.00** |
| Methodology | **5.00** | **5.00** | **5.00** | **5.00** | **5.00** |
| Organization | 6.50 | 6.73 | 6.80 | **6.88** | 6.67 |
| Clarity | **7.50** | 7.33 | 7.40 | 6.75 | 7.17 |
| Engagement | 6.00 | 6.00 | 5.80 | 5.88 | **6.17** |
| Overall | 5.97 | **6.01** | 6.00 | 5.90 | 6.00 |
| Time [s] / Tokens | — | 278 / 15,585 | 122 / **8,098** | 191 / 10,598 | 59.33 / Unavailable |

*Table 1. Average scores across papers and scored trials (1-to-10 rubric); bracketed counts show papers scored out of six. AXA variants use K=3; Codex uses K=1; each human reference is scored once. Quality means weight scored papers equally after averaging their scored attempts; failed generations are excluded. Time/token means include failed trials and exclude post-hoc judging and unreported embeddings. Codex's 59.33 s is reading/drafting authoring time, not comparable automated generation time. The critic is score-only in this comparison; scientific criteria are capped at 5.*

AXA Final completed 15/18 attempts versus V1's 7/18, but did not complete more attempts than the no-critic variant. Its higher pass@3 coexists with lower pass^3 than that variant. A 6.01 versus 6.00 quality mean does not establish superiority, particularly with missing outputs, same-model judging, and six papers. This run does not measure the benefit of the automatic critique-revision loop or human revisions.

<!-- PAGEBREAK -->

## 3. Runtime, failures, and tested improvements

| Paper | Human | AXA Final<br>with critic (K=3) | AXA Final<br>without critic (K=3) | AXA V1<br>(K=3) | Codex<br>(K=1) |
|---|---:|---:|---:|---:|---:|
| PEPTIC | 5.20 | 5.73, ✅, ✅ | 5.60, ✅, ✅ | **5.80**, ✅, ❌ | **5.80**, ✅, ✅ |
| VITAMINS | 5.80 | —, ❌, ❌ | —, ❌, ❌ | —, ❌, ❌ | **6.20**, ✅, ✅ |
| ANDROMEDA | 6.20 | 6.00, ✅, ❌ | 6.20, ✅, ✅ | 5.80, ❌, ❌ | **6.40**, ✅, ✅ |
| PREOXI | 6.20 | **6.27**, ✅, ✅ | 6.20, ✅, ✅ | 5.80, ✅, ❌ | 5.40, ❌, ❌ |
| PREVENT | **6.20** | **6.20**, ✅, ✅ | **6.20**, ✅, ✅ | **6.20**, ✅, ❌ | **6.20**, ✅, ✅ |
| CHALLENGE | **6.20** | 5.87, ✅, ❌ | 5.80, ❌, ❌ | —, ❌, ❌ | 6.00, ❌, ❌ |

*Table 2. Average overall score across scored trials, pass@K, pass^K for each paper. ✅ means pass and ❌ means fail; ties with the human reference pass. A dash means no scored output; generation failures still count as failures. Bold identifies the highest mean for each paper. With K=1, Codex's pass@1 and pass^1 are identical.*

AXA Final used about 2.27 times the generation time and 1.92 times the reported tokens of the no-critic variant. No hosted API charge is reportable.

**Failure 1: unavailable evidence IDs.** Development traces showed revisions citing chunks that the writer had not retrieved. Rejecting those outputs identified the defect but did not reliably prevent its recurrence. The change constrains decoding to supplied source IDs, retains runtime membership checks, and transfers exact canonical passages when the critic introduces additional evidence. Regression tests reject invented IDs and test evidence promotion across correction paths. This improves the enforced citation contract; an existing ID still does not prove that the passage supports the claim. No isolated real-model before/after causal gain is claimed.

**Failure 2: length repair changed numeric claims.** In VITAMINS/AXA Final/attempt 1, posts reached 324, 283, and 286 characters including prefixes. Targeted shortening was rejected because it changed numeric claims. All three Final attempts and all three no-critic attempts failed generation for VITAMINS. Numbering-aware budgets, targeted rewrites, numeric-preservation checks, and error-informed retries retain the valid draft or report failure instead of silently truncating or accepting altered results. The residual failure remains in the metrics; a formatting safeguard prevented evaluation rather than rescuing the run.

**Earlier correction-loop failures.** The archived `comparison-all` analysis records four initial length failures and seven downstream critic/correction failures for Final AXA; seven complete drafts survived downstream errors. The implemented response adds detailed rejected-output logs, bounded repairs, and separate retained-draft quality reporting. The later score-only run completed more pipelines, but changed verification/correction policy, so it cannot establish that the full automatic loop was fixed.

<!-- PAGEBREAK -->

## 4. Human control and threat model

The protected assets are paper content, the integrity of evidence and drafts, reviewer decisions, preferences, credentials, and local artifacts. Untrusted inputs include uploaded documents, retrieved passages, drafts, feedback, and model-produced JSON. A malicious passage could request fabricated benefits, evidence substitution, instruction bypass, or persistent preference changes. Model mistakes can produce similar harms without an attacker.

The model receives bounded search/revision capabilities, not a general shell or X publishing tool. Prompts identify outside content as data; schema/runtime checks constrain IDs and arguments; canonical source text is recovered locally. These controls address tool misuse and source substitution, but do not make prompt injection or factual hallucination impossible. Clinical claims still require competent human source review, especially in the evaluated deferred-verification mode. Typed result-table and sentence verification are implemented, but development exposed extraction/alignment failures; more verification stages alone did not guarantee a dependable pipeline.

The CLI separates draft acceptance from explicit preference-save approval. Rejected revisions do not silently replace the current thread or authorize memory writes. Checkpoint recovery is tested without repeating completed search steps; a partially executed node may run again. MCP is a protocol boundary, not an operating-system sandbox. The browser server binds to loopback, rejects cross-origin access, bounds uploads, and renders source/model text as text. It is a single-user local interface, not an authenticated public service. Logs and configured remote model endpoints can expose paper text; deleting a preference does not erase historical traces or checkpoints.

Scripted cases cover injected source text, unsupported reviewer requests, tool failures, and approval boundaries.

## 5. Interpretation and next steps

AXA provides an inspectable drafting workflow and stronger completion than the frozen V1 in this batch. It does not establish factual equivalence to an expert thread or a reliable autonomous clinical summarizer.

In future work, I intend to connect my agent its own X account and to have it access, retrieve, and report on new clinical studies as they come out.

## Implementation Notes

- **Models used:** local `axa-local` chat/judge and `axa-embed-cpu` embeddings; repository configuration specifies Qwen2.5 7B/EmbeddingGemma. Codex assisted implementation and authored fixed baselines; exact baseline model ID and token usage were unavailable.

<!-- PAGEBREAK -->

## References and supporting artifacts

1. LangChain. *LangGraph overview*. https://docs.langchain.com/oss/python/langgraph/overview. Accessed December 9, 2026.
2. Model Context Protocol. *Architecture overview*. https://modelcontextprotocol.io/docs/learn/architecture. Accessed December 9, 2026.
3. Hugging Face. *Agentic RAG*. https://huggingface.co/docs/smolagents/examples/rag. Accessed December 9, 2026.
4. Google DeepMind. *Towards Autonomous Mathematics Research*. https://arxiv.org/html/2602.10177v3. Accessed December 9, 2026.
5. The PEPTIC Investigators, et al. Effect of Stress Ulcer Prophylaxis With Proton Pump Inhibitors vs Histamine-2 Receptor Blockers on In-Hospital Mortality Among ICU Patients Receiving Invasive Mechanical Ventilation: The PEPTIC Randomized Clinical Trial. *JAMA*. 2020;323(7):616-626. [doi:10.1001/jama.2019.22190](https://doi.org/10.1001/jama.2019.22190).
6. Fujii T, Luethi N, Young PJ, et al. Effect of Vitamin C, Hydrocortisone, and Thiamine vs Hydrocortisone Alone on Time Alive and Free of Vasopressor Support Among Patients With Septic Shock: The VITAMINS Randomized Clinical Trial. *JAMA*. 2020;323(5):423-431. [doi:10.1001/jama.2019.22176](https://doi.org/10.1001/jama.2019.22176).
7. The ANDROMEDA-SHOCK-2 Investigators, et al. Personalized Hemodynamic Resuscitation Targeting Capillary Refill Time in Early Septic Shock: The ANDROMEDA-SHOCK-2 Randomized Clinical Trial. *JAMA*. 2025;334(22):1988-1999. [doi:10.1001/jama.2025.20402](https://doi.org/10.1001/jama.2025.20402).
8. Gibbs KW, et al. Noninvasive Ventilation for Preoxygenation during Emergency Intubation. *N Engl J Med*. 2024;390(23):2165-2177. [doi:10.1056/NEJMoa2313680](https://doi.org/10.1056/NEJMoa2313680).
9. Casey JD, Janz DR, Russell DW, et al. Bag-Mask Ventilation during Tracheal Intubation of Critically Ill Adults. *N Engl J Med*. 2019;380(9):811-821. [doi:10.1056/NEJMoa1812405](https://doi.org/10.1056/NEJMoa1812405).
10. Courneya KS, et al. Structured Exercise after Adjuvant Chemotherapy for Colon Cancer. *N Engl J Med*. 2025;393(1):13-25. [doi:10.1056/NEJMoa2502760](https://doi.org/10.1056/NEJMoa2502760).
11. Young PJ (@DogICUma). *Discussion of the PEPTIC trial* [X thread]. [https://x.com/DogICUma/status/1218106466118389760](https://x.com/DogICUma/status/1218106466118389760).
12. Faust J (@jeremyfaust). *Discussion of the VITAMINS trial* [X thread]. [https://x.com/jeremyfaust/status/1218133483068981253](https://x.com/jeremyfaust/status/1218133483068981253).
13. Prager R (@ross_prager). *Discussion of the ANDROMEDA-SHOCK-2 trial* [X thread]. [https://x.com/ross_prager/status/1983545114828882413](https://x.com/ross_prager/status/1983545114828882413).
14. IMCrit (@IM_Crit_). *Discussion of the PREOXI trial* [X thread]. [https://x.com/IM_Crit_/status/1962990888172585282](https://x.com/IM_Crit_/status/1962990888172585282).
15. IMCrit (@IM_Crit_). *Discussion of the PREVENT trial* [X thread]. [https://x.com/IM_Crit_/status/1961881424908198132](https://x.com/IM_Crit_/status/1961881424908198132).
16. Mark N (@nickmmark). *Discussion of the CHALLENGE trial* [X thread]. [https://x.com/nickmmark/status/1929273606472597610](https://x.com/nickmmark/status/1929273606472597610).


**Primary result records:** [comparison summary](submission/comparison/summary.md), [machine-readable scores](submission/comparison/summary.json), [saved plan](submission/comparison/plan.json), and [time/token summary](submission/comparison/usage_summary.md). These saved local records supply Tables 1-2; no scores were regenerated for this report.

**Failure and implementation evidence:** [VITAMINS attempt 1](submission/comparison/vitamins/axa_final/1/generation.json), [development changes and failure analysis](docs/COMPARISON_EVALUATION.md), [typed verification design](docs/RESULT_VERIFICATION.md), [20-case catalog](docs/EVALUATION_CASES.md), [current test results](submission/offline-tests.xml), and [baseline provenance directory](files/documents/codex_tweets/eight_post_threads).

**Reproduction and presentation:** [CLI setup/evaluation](README_RUN.md), [manual-review protocol](docs/EVALUATION.md), [browser UI guide](README_WEB.md), [full architecture](files/diagrams/AXA_Architecture_Final.pdf), [original V1 report](https://github.com/usc-agentic/ee599-designing-and-building-autonomous-ee599-agentic-applic-danjilani/blob/v1/REPORT_V1.md), and [demonstration video](https://youtu.be/j3j8aKlg9rg). The frozen V1 commit is `21299797643fdf072b700e36174925b765f9c5a9`. Selected scores, outputs, evidence, traces, and test results are included in the submission directory; ordinary local runs and checkpoints remain excluded.
