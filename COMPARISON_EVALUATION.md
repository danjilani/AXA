# Comparing final AXA with the references and baselines

`files/AXA_compare.py` implements the critic-score experiment. The older
`AXA_eval.py` remains available for its separate semantic-similarity experiment.
These metrics answer different questions; do not combine them under one label.

For the current provisional closeout protocol, use `--manual-review` as described
in [the run guide](MANUAL_REVIEW_RUN.md). The default manifest now includes six
papers, including PEPTIC as a separately labeled development case.

## Frozen cases and inputs

`files/evaluation_cases.json` selects VITAMINS, ANDROMEDA-SHOCK-2, PREOXI,
PREVENT, CHALLENGE, and PEPTIC. PEPTIC is marked `evaluation_role=development`
because it was used during tuning. Reports warn that all-case averages include
this development case and are not untouched held-out results. All systems receive the same **main paper text**, without supplements or
reference tweets in their generation prompts. The manifest records source hashes,
reference hashes, code identity, tag commit, dependencies, and model settings.
Choose cases before inspecting outputs; do not tune prompts on these results and
still describe them as untouched held-out results.

“GT” means the designated human reference, not an objectively perfect answer.
VITAMINS is an independent commentator's thread; the ANDROMEDA reference's author
relationship has not been verified. The three clinical replacements are full
clinician-commentary threads, not verified paper-author threads: IMCrit on PREOXI
(12 posts) and PREVENT (11 posts), and Nick Mark on CHALLENGE (16 posts). The
evaluator preserves all reference posts, including references longer than 10 posts.

The three replacements study [preoxygenation](https://pmc.ncbi.nlm.nih.gov/articles/PMC11282951/),
[bag-mask ventilation](https://pubmed.ncbi.nlm.nih.gov/30779528/), and
[exercise after colon-cancer chemotherapy](https://pubmed.ncbi.nlm.nih.gov/40450658/).
Run `python download_clinical_evaluation_papers.py` from `files/` to restore them.
Each includes the full published-paper PDF and extracted text, the archived
human thread and media, and provenance metadata. Supplement downloads were
blocked or returned non-PDF pages and are recorded as unavailable. The comparison
uses main papers only. Older non-clinical collections and the failed FlashAttention
smoke run remain historical records and are excluded from the active manifest.

## Systems

| Identifier | Generation behavior |
|---|---|
| `axa_final` | Current hybrid RAG; 5–10 posts, target 8; critic target 9, maximum 5 corrections; revise/regenerate routing retained. |
| `v1` | Actual code/prompts/utils from the `v1` Git tag, loaded in an isolated subprocess. Its original behavior, including its 1–8-post schema, remains intact. |
| `codex_fullpaper` | Defaults to a fixed, Codex-authored eight-post thread for each paper. Optional CLI mode generates independent full-paper threads. No RAG or automated critic loop during baseline authorship. |
| `axa_no_critic` | Current hybrid RAG and generation loop with critic assessment and critic corrections disabled. Character checks, numbering, sentence/output validation, and citation safety remain active. |

All AXA runs disable human review and preference memory. Current AXA runs get their
own checkpoint database. The v1 snapshot uses the current Python environment and
recorded dependency versions, rather than pretending to reproduce an unavailable
historical environment. It is extracted locally without changing your checkout.

### Fixed authored Codex baseline (default)

The six eight-post threads are in
`files/documents/codex_tweets/eight_post_threads/`, with a readable `thread.md`,
machine-readable `state.json` and `provenance.json` for each paper. Codex read each
main paper in full for this task. Existing conversation context included prior
dataset/results discussions; these are context-exposed authored baselines, not
fresh blind model trials. For the original five, reference threads were not opened
during authorship. PEPTIC's reference metadata and first post were viewed while
validating inputs, and its earlier development exposure is explicitly recorded.
No RAG, automated critic or human revision loop was used. Numbering and length
validation are mechanical. Authoring wall-clock measurements and unavailable
per-paper token counts are documented in `AUTHORING_METRICS.md`.

`--codex-baseline-mode fixed` is the default. Imports require neither Codex CLI
nor a generation model. Source/content hashes are validated and pinned in the
comparison plan. A different artifact requires a new output directory. Each paper
supplies **one** fixed Codex artifact, even when AXA uses `--attempts 3 --k 3`.
Codex therefore reports **pass@1/pass^1**; its pass@3/pass^3 are unavailable.
The runner does not duplicate one thread into three independent trials. Average
scores still use the same judge rubric as the other systems.

From `files/`, import all six without making model calls:

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py generate --systems codex_fullpaper --output evaluation_results/codex-fixed-baseline
```

To score them later with your running Ollama judge, use the same options and folder,
replacing `generate` with `score`. Old comparison results remain unchanged.

### Independent Codex CLI trials (optional)

Use `--codex-baseline-mode cli --codex-model YOUR_ACCESSIBLE_MODEL` to generate
fresh repeated trials. The Codex CLI uses its own authentication and model; it is **not** a local Ollama
model relabeled as Codex. Pass `--codex-model` to select an available model explicitly.
CLI generation requires that model flag when the Codex baseline is selected, instead
of silently repeating the known inaccessible CLI default fifteen times. Model
availability is still an account/provider property; specifying a name does not
guarantee access. To run just the Ollama systems, use
`--systems axa_final v1 axa_no_critic`.
User CLI configuration is ignored; authentication still works. Tools and browsing
are prohibited in its prompt, its working directory contains only trial artifacts,
and detected tool use invalidates the trial. Each attempt is a fresh invocation.
The entire source is supplied without truncation; a context/provider rejection is
a failed attempt. The resulting thread is validated and numbered without changing
its prose. A length/schema failure is recorded rather than silently rewritten.
`generation.md` records actual elapsed time and reported usage for each Codex
attempt; `codex_events.jsonl` retains the raw provider events. Unknown usage is
reported as unknown. Normal internal model deliberation is not a separate critic.

## Rubric and success rule

A separate post-hoc assessment grades **whole threads** using the exact criteria
and scale read from `files/prompts/thread_critic.txt`:

1. Results relevance, 1–10.
2. Paper methodology, 1–10.
3. Thread organization, 1–10.
4. Clarity, 1–10.
5. Engagement, 1–10.

The arithmetic mean is computed in Python. A generated attempt wins only if its
mean is **greater than or equal to** the reference mean. Ties pass. There is no extra
cosine-similarity threshold. The assessment sees neither system identity nor
whether a thread is a reference, and never reuses AXA's in-loop critic scores.
It includes per-criterion reasons and supporting evidence IDs. Historical GT
threads are not penalized simply for exceeding the generator's length range.

The auditor now adds [typed result verification](RESULT_VERIFICATION.md): it
extracts source-only result records, reviews them against their cited source
sentences, extracts the post's actual statistical assertions, and compares their
types, groups, values, units, uncertainty and context. The full table, rejected
rows and comparisons are retained under `factuality_audit`. Unknown or unparsed
assertions remain unverified; real source IDs do not automatically verify meaning.
Finished source tables are cached by evidence/version/model instance. This adds
model calls and latency; changed evidence requires extraction again.

Before assigning the five scores, the judge performs a separate claim-level
audit. It checks every post in batches of at most three, keeping the same shared
evidence packet for every system and the GT. This bounds response size for long
references without omitting their remaining posts. The audit explicitly compares
endpoint/arm/time-point associations, primary versus secondary outcomes,
observed versus assumed effects, interim versus final enrollment, and harms.
Each source passage is deterministically split into numbered sentence/excerpt
spans. The model selects `sentence_ids`; **it does not generate source quotations
or chunk IDs**. Python resolves each selection to exact original text, start/end
offsets and its parent chunk ID. Internal PDF line breaks, hyphenation and headings
are retained, so a model's normalization of them can no longer invalidate a quote.
Multiple selected spans remain separate quotations, rather than a fabricated
continuous paragraph. Sentence boundaries are heuristic and chunk edges may be
partial sentences; adjacent IDs can be selected when needed.

The auditor also references each generated/reference post by its existing
`post_number`, rather than copying a claim quotation. It returns one whole-post
factual assessment (the legacy `claims` container holds at most one item), or an
empty assessment with a reason for a nonfactual post. Python attaches the exact
original post body to the saved `claim` field and correction feedback. There is
no model-generated claim-text field, so paraphrasing “While ...” as “The ...”
cannot produce an exact-copy failure. Duplicate, missing and out-of-range post
numbers still fail validation. For mixed posts, the explanation identifies the
specific issue and the selected sentences must support the post's numeric claims.

Runtime validation checks selected IDs, exact resolved source spans, post-number
coverage and written numeric values. Unknown selections
are rejected even if a provider ignores the constrained decoding schema.
The final scoring model's citation fields are also restricted to the supplied
evidence IDs. Schema/ID errors receive error-informed correction with at most
three retries. That retry does not repeat the factual audit or silently replace
invalid citations; exhaustion remains a visible judge error.
Unverifiable values cannot be marked supported merely
because a similar number occurs elsewhere in the paper. Missing evidence remains
insufficient evidence rather than an invented contradiction.

A source-backed **major contradiction caps both results relevance and methodology
at 2/10**. Other contradictions or insufficient evidence cap the affected science
criterion at 5. The other three scores remain separate; the reported score is
still the arithmetic mean of the five final criterion scores and the strict
mean-versus-reference win rule is unchanged. `score.json` and reference scores
retain `factuality_audit`, `uncapped_scores`, and `score_caps`. Numeric spelling
or rounding absent from a supporting quotation can be conservatively marked
unverified; manually audit these findings as well as apparent wins. Quote and
coverage validation do not prove semantic entailment. This remains a fallible
model-assisted assessment; a larger/separate judge is still advisable.

Scoring uses additional model calls (one audit call per three posts, with up
to three validation retries per batch, then the holistic score). Allow for that
runtime when scheduling the experiment; each call uses `--judge-timeout`.

With the default three predeclared attempts per paper/system:

- `pass@3`: at least one of those attempts beats that paper's reference.
- `pass^3`: all three beat it.
- The reported values are the fraction of eligible papers satisfying each rule.
- Reports also include individual scores, score differences, wins, and win rates.

`summary.md` also reports the reference and every architecture's average overall
score and each of the five criterion averages (all on the 1–10 scale), plus
overall means per paper. Attempts are averaged within each paper first; scored
papers then receive equal weight. Each GT thread contributes once per paper,
regardless of the number of architectures/attempts. Failed generation or judging
does not create an artificial score of zero. Scored-thread and paper counts are
shown, and absent scores display as `N/A`. Partial coverage can bias an average;
compare coverage as well as scores. Generation failures still count as losses in
pass metrics when the reference is scorable.

To add these summary tables to an already scored experiment without any model
calls or changing its frozen generation configuration:

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py report --output evaluation_results/comparison
```

`report` reads the experiment's saved plan, attempts and score artifacts and
updates only `summary.json`/`summary.md`. It cannot fill missing grades. Use the
experiment's actual folder path; historical failed runs may still show `N/A`.

These are observed any/all indicators, not a probability estimate from a single
run. If `--attempts` exceeds `--k`, the first k predeclared attempts determine the
pass metrics; all attempts remain in the detailed report and win-rate denominator.
Deterministic models can repeat identical outputs; repeats are not fabricated
independent samples. Retain the declared temperature/model settings in the report.

Generation errors, invalid final artifacts, incomplete generation, and timeouts
are losses. A missing attempt or a judge/reference scoring error is **unscorable**,
not score zero. Cases with an unscorable member of their first k attempts are
excluded from the macro denominator and prominently counted as ineligible.
Do not present a partial comparison as the complete six-paper result. Identify
PEPTIC as development data when reporting the combined aggregate.

The default evidence policy supplies up to 32,000 characters from 16 evenly spaced
main-paper excerpts, selected independently of all threads. Both GT and every
system receive the identical packet; offsets and hashes are saved in
`evidence.json`. This fits local contexts more readily but can miss key material
or cut across paragraphs. Use `--evidence-characters 0` for the entire paper and
a judge with sufficient context. Neither setting proves factual correctness.
A stronger separate judge (`--judge-model`) is preferable to the same small model
used by AXA. Manually audit at least five scoring decisions against the paper,
especially close wins and failures; record same-model bias and excerpt limits.

## Running

In PowerShell, from `agentic_project_V1/files`, activate the existing environment
or call its interpreter explicitly. Ollama should already be running with
`axa-local` and `axa-embed-cpu` installed. Fixed Codex imports need no model
service; CLI mode needs installed/authenticated Codex. No new dependencies are required.

First inspect the plan (no model requests):

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py plan --output evaluation_results/comparison
```

The default is **54 AXA generation runs plus six fixed Codex imports**, plus up
to 6 reference assessments and 60 candidate assessments. Current AXA also calls
its critic during generation. With the current six cases, CLI mode instead
schedules 72 independent generation attempts, including 18 Codex CLI calls
through your configured account.

Generate, then score using the same settings and output folder:

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py generate --output evaluation_results/comparison
.\.venv\Scripts\python.exe -B AXA_compare.py score --output evaluation_results/comparison
```

Or use `run` to do both. `--trial-timeout` defaults to 3,600 seconds per generation;
`--request-timeout` defaults to 300 seconds per generation request;
`--judge-timeout` defaults to **1,200 seconds (20 minutes)** per post-hoc assessment,
including GT grading. The in-loop critic and its factual auditor now have their
own `--critic-timeout`, also **1,200 seconds** by default. The writer retains its
300-second `--request-timeout`. The overall `--trial-timeout` still caps the whole
generation run, including all critic rounds. These are caps, not
estimated run times. Failed attempts remain recorded; rerunning does not replace
them with better attempts. An interrupted started attempt is retained as a failure.
Successful grades are cached by their input/configuration fingerprint. Judge
errors can be retried with `score`. Configuration/source/code changes require a
new experiment directory. Repeat any custom flags on all commands.

For a smaller smoke experiment, keep the same flags across commands:

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py run --output evaluation_results/comparison-clinical-smoke --cases preoxi --systems axa_no_critic --attempts 1 --k 1
```

For full-paper judging with a different installed Ollama model:

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py run --output evaluation_results/comparison-full --judge-model YOUR_JUDGE_MODEL --evidence-characters 0
```

Inspect `summary.md` and `summary.json`, then each trial's `score.json`,
`comparison.json`, `thread.md`, and `generation.json`. Failures retain logs and
statuses. Fixed Codex threads include authoring provenance; CLI mode has per-attempt
elapsed/usage Markdown. AXA stores actual provider
usage events in `usage.jsonl`. All experiment artifacts are under the already
ignored `evaluation_results/` directory. Reports never substitute fabricated runs
or estimates for real model measurements.

For new AXA trials, `model_calls.jsonl` retains raw model responses, including
rejected text/JSON, and provider errors. Model callbacks are attached directly to
the client so responses survive structured-output parsing failures.
`validation_errors.jsonl` records each current-AXA draft validation failure with
field names, issue types, rejected inputs, and the previous rejected draft where
available, including failures subsequently repaired. `error.json` retains the
final traceback and exception/cause chain; `generation.json` links to it.
The v1 code remains unchanged and receives only external callback/error logging.
Judge validation failures include rejected output and structured errors in
`*_score.json`/`score.json`; raw judge responses are in the experiment-level
`judge_model_calls.jsonl`. No rejected prose is silently accepted or truncated.
These diagnostics cannot recover raw drafts discarded by the older smoke runner.

## Reliability changes after comparison-all

The **same sentence-selection audit now runs inside each AXA critique**, before
the editorial scores. Its findings are saved in `critic_review.factuality_audit`
and the critic history. Incorrect factual claims become explicit
`factual_corrections`, including the affected post, original claim, explanation,
selected evidence IDs and required action. In the writer's compact
`critic_feedback`, exact source text is supplied once in
`verified_source_sentences` and referenced by sentence ID, avoiding repeated
quotations that would inflate the model context. The source passages are still
promoted to the writer's retrieved evidence before correction.

Python enforces score caps and appends factual corrections even if the editorial
critic overlooks them. A major contradicted claim forces catastrophic-error
routing through the existing regeneration path; other findings request revision.
When selected evidence is available, those errors are corrected before unrelated
style/methodology retrieval. Missing evidence requests retrieval. The replacement
thread is audited again on its next critique before it can meet the target. A
verifier failure preserves the accepted draft and records `critic_error`; it
cannot masquerade as a successful fact-check. The no-critic baseline omits this
in-loop audit, while both architectures still receive the same post-hoc evaluation.

These changes add audit calls to each critique round as well as final evaluation.
The verifier receives a heuristic reading-order shortlist favoring relevant
measured results, while retaining access to all supplied sentence IDs. A shortlist
is not a verified finding. Length-only repairs now receive the original post and
protected numeric values without the paper context, to avoid adding new results
or confidence intervals during copy editing. A 200-character target leaves margin
for the final numbering prefix; runtime length, numeric and sentence checks remain.

The number of correction rounds remains bounded by the configured budget. Source
selection prevents reconstructed quotations; it does not guarantee that a small
model interprets every selected sentence correctly.

For a shorter diagnostic run, comparison now exposes `--critic-iterations` and
`--critic-target` (defaults remain 5 and 9). Use a new folder and repeat the same
flags on generate/score commands. For example, from `files/`:

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py run --output evaluation_results/sentence-smoke --cases preoxi --systems axa_final axa_no_critic --attempts 1 --k 1 --critic-iterations 1
```

This one-round smoke test is a development diagnostic, not the five-round final
experiment. The new graph regression test uses the real audit, critic routing,
canonical evidence promotion and replacement re-check, with scripted model
responses; older control-flow tests isolate auditing with an explicit test double.

Current AXA now attempts to shorten only each overlong post, using its exact
numbering-aware body budget, before retrying the whole draft. Other posts and
citation IDs are preserved. Rewrites changing numeric values or returning
fragments/overlong text are rejected, never sliced into compliance. Existing
outer retry budgets remain in effect. These are format repairs in both current
AXA architectures, not extra scientific critic rounds. The frozen v1 is unchanged.

The in-loop critic's decoding schema now limits criterion citations to actual
supplied source IDs and incomplete-post references to the actual post numbers.
Runtime membership validation is retained for providers that ignore constraints.
Unknown citations are never silently dropped or reassigned.

Pipeline success and available-draft quality are now reported separately. If a
critic/revision error leaves a complete format-valid draft, the post-hoc judge
can grade it into `retained_score.json`. It appears in the secondary
**Available-draft quality** table, with its own counts. It remains a failed run
in primary pass metrics and is excluded from the primary successful-pipeline
average. Incomplete or invalid drafts are not promoted to usable outputs.
Generation records also expose pipeline success, artifact availability and the
specific critic/revision errors.

`comparison-all` exposed four initial length failures and seven critic/correction
failures in final AXA, versus only three initial length failures without the critic.
Seven complete drafts survived those downstream errors. The four successful final
AXA pipelines all reached the five-round critic limit below target 9. More model
calls and a demanding target create more opportunities for schema/citation/length
failures, while the small model also made numerical interpretation errors. These
observations explain this batch; they are not evidence that the fixes already
improve actual-model performance.

The old result folder and its original measurements remain unchanged. New prompts,
grading methodology and code require a new experiment directory. `report` only
reformats saved scores; it does not retroactively fact-check old scores. Treat the
inspected cases as development evidence after using them to guide these changes,
and disclose this when reporting further results on the same cases.

The former smoke run also exposed a separate Codex model-access failure. This
update does not change your account's accessible models. Fixed mode bypasses that
CLI dependency; select an accessible `--codex-model` when choosing CLI mode.

Offline verification:

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests/test_comparison.py -q -p no:cacheprovider
```
