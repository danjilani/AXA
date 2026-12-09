# Comparison methodology and development history

See [the evaluation guide](EVALUATION.md) for executable commands and metric definitions.
The final [snapshot](../submission/comparison/summary.md) preserves the actual
scores and failures used in the report. Its manual-review mode scores once,
defers independent factual verification, caps scientific criteria, and disables
automatic critic corrections. It does not evaluate the full automatic loop.

## Source and baseline controls

The six cases are listed in `files/evaluation_cases.json`. Main papers and human
reference threads are stored separately; generation indexes the main papers only
for comparison. Reference threads enter only the post-hoc evaluator. The judge
receives the same deterministic source excerpts for reference and candidates.
Its rubric uses results relevance, methodology, organization, clarity and engagement.

Frozen V1 is extracted from the `v1` Git tag into an isolated worker. Current AXA
and the no-critic variant use the current implementation. Fixed Codex baselines
are imported once per paper, with their source/content hashes checked. Their
provenance records prior exposure and unavailable model/token information.
They are not independent repeated trials.

The saved plan records model aliases, temperature-related worker settings,
retrieval budgets, timeouts, source hashes and the then-current code hash.
The reference/candidate judge uses the same local alias, so the separate call is
not independent model corroboration. Reused cases are development evidence.

## Trace-driven changes and residual failures

Earlier development failures exposed invented citation IDs, overlong posts,
truncated/incomplete output, and failed scientific verification. The current
implementation restricts citation decoding to supplied IDs, validates membership
at runtime, uses exact canonical source passages, and provides rejected-output
feedback. Targeted length repairs preserve numeric claims and sentence boundaries.
A bounded retry can still fail; invalid output is never silently accepted.

The archived `comparison-all` experiment produced four initial length errors and
seven downstream critic/correction failures among Final AXA's 15 attempts. Seven
complete drafts survived downstream failures; the four successful pipelines
exhausted five correction rounds below target 9. Selected original diagnostic
records are supplied under [development evidence](../submission/development).
That experiment used a different verification/correction protocol from the final
score-only run; its differences do not establish an isolated causal improvement.

In the final snapshot, VITAMINS failed all current-AXA generation attempts because
numbering-aware length repair changed numeric claims. See the
[original failed record](../submission/comparison/vitamins/axa_final/1/generation.json)
and [rejected outputs](../submission/comparison/vitamins/axa_final/1/validation_errors.jsonl).
Successful source-ID/schema checks alone do not establish factual support.

The application implements typed result/sentence verification, critic corrections,
regeneration, human revision verification and separately approved memory. These
are not all enabled in the reported manual-review comparison. The report and
[verification design](RESULT_VERIFICATION.md) distinguish those capabilities.
