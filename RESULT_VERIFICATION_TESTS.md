# Result verification test report

This is the original typed-verifier report. For the subsequent row-isolation,
targeted repair and error-reporting fixes, see the
[current repair test report](ISOLATED_REPAIRS_TESTS.md).

The implementation combines source-only typed result extraction, source review,
post-only claim extraction, immutable claim-to-row matching and Python comparisons.
It is integrated into both the AXA critic and the comparison judge. This report
separates software correctness checks from real model accuracy.

## Final regression run

**477 passed, 0 failed, 0 errors, 0 skipped**, in **95.82 seconds**.
Interpreter: the project's `files/.venv`, **Python 3.13.5**.
One dependency deprecation warning came from the existing `langchain-community`
BM25 import. The focused result/sentence suite passed **204 tests** in 7.32 seconds:
193 result-table tests and 11 sentence-verification tests.

Command, from `files/`:

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider --basetemp=evaluation_results/pytest-result-retry-release --junitxml=evaluation_results/result-verification-tests-release.xml -o junit_family=legacy
```

Machine-readable evidence: [JUnit XML](files/evaluation_results/result-verification-tests-release.xml).

## What the tests establish

| Area | Cases exercised |
|---|---|
| Required versus nullable fields | All six result kinds, every required context field, unknown keys, absent annotations, subgroup identity and all timing states |
| Numerical validity | Strict types, booleans/strings, NaN/infinity, percentages, event counts/denominators, negative ratios, CI ordering and percent-level convention, valid p-value bounds |
| Filling and reviewing rows | Golden event, continuous, effect, interaction-test, qualitative and enrollment rows through production extraction/review; mean/median, SD/IQR and source-only correction |
| Exact provenance | Real sentence IDs, quoted text and offsets; complete field manifests; invented/missing/duplicate citations; changed source hashes; invented numeric values in numeric and text fields |
| Statistical association | Wrong outcome category, thresholds, timing, overall/subgroup scope, enrolled/planned/interim count roles, wrong summary/unit/measure, reversed treatment values, effect direction, CI limits and p-value operators |
| Difficult source cases | PDF confidence-interval hyphenation, percentage physiological readings versus event rates, CI versus IQR, median difference versus group median, assessment minutes versus measurements, HR period versus survival probability time point |
| Independent claims | Post extractor cannot see the source answer; matcher cannot edit values/groups; original post spans; safe group aliases; unknown/ambiguous aliases; Python computes omitted-number coverage |
| Conservative decisions | Correct claims supported; source-backed mismatches contradicted; missing evidence unverified; unapproved source rows cannot prove or contradict claims; no unreported rounding/conversions |
| Error handling | Initial attempt plus at most three schema retries; rejected objects returned to the model and retained in diagnostics; numeric errors identify values/fields/IDs; bounded source-review repair; transport errors remain visible; failed requests not cached |
| Caching and integration | Source/model identity, deep-copy isolation, 16-table bound, long-input batching/context, critic score caps, factual correction instructions, graph regeneration and subsequent re-audit |

The scripted model responses deliberately include malformed or dishonest outputs.
They exercise the actual production validation and graph/audit integration, but do
not measure how often an LLM extracts a paper correctly.

## Real local model diagnostic

The final run uses the real local `axa-local` 7.6B model at temperature 0, with
exact excerpts from the local PREOXI and CHALLENGE papers. There are 11 planned
claim probes across three cases. This is a small diagnostic, not a whole-paper
accuracy benchmark.

The PREOXI median table was reused from an earlier **live** extraction after
revalidating its source hash, schema, identities, exact quotations and source
review. Its recorded provenance is preserved. The fresh PREOXI primary and
CHALLENGE extractions use the final code and final retry payload.

The reviewed median row correctly contains NIV 99% (IQR 95–100) versus oxygen mask
97% (IQR 89–100), the secondary-outcome label and the induction-to-two-minutes
assessment window. However, that table omits the separately reported median
difference; its source reviewer did not flag the omission. A correct retained row
does not demonstrate complete extraction of a source passage.

**Live outcome: none of the three cases passed end to end.** Total case time was
approximately **612.4 seconds**. Do not interpret the passing Python suite as a
passing local-model benchmark.

| Live case | Source-table outcome | Completed claims / planned | Exact expected verdicts | Final status |
|---|---|---:|---:|---|
| PREOXI median | Valid reviewed group-median row reused and revalidated | 3/4 | 2/3 | Error on fourth claim after four extraction attempts |
| PREOXI primary result | No accepted table | 0/4 | Not scored | Timing value `2` cited only to a sentence without that value; all four attempts rejected |
| CHALLENGE survival | No accepted table | 0/3 | Not scored | Timing value `8` cited only to the HR sentence without that interval; all four attempts rejected |

For the three completed PREOXI checks, the correct median claim was supported and
the incorrect mean claim contradicted. The “success rates” claim was marked
`insufficient_evidence`, whereas the probe expected `contradicted`. It was blocked
from approval but did not receive the expected verdict. The swapped-group claim
could not be evaluated because the model repeatedly extracted the explicitly
stated median as an event rate. **Eight planned probes remain unscored due to
errors; they are not passes.** None of the two completed incorrect claims was
supported, but this tiny completed sample establishes no general accuracy rate.

Final artifacts: [live report](files/evaluation_results/result-verification-live-retry/report.md),
[per-case JSON](files/evaluation_results/result-verification-live-retry/report.json),
[actual model calls and token usage](files/evaluation_results/result-verification-live-retry/model_calls.jsonl).
The [initial diagnostic](files/evaluation_results/result-verification-live/report.md)
also remains available. Adding rejected outputs and more precise numeric errors
to retries did not resolve these local-model failures.

Artifacts retain raw prompts/responses, rejected outputs, token usage, elapsed
times, source excerpts, tables and comparisons. The initial run is also retained,
so the retry improvement does not erase earlier failures.

## Interpretation and limits

The Python checks enforce the tested structural, provenance and numerical rules.
They do **not** establish that every possible source-to-result association is
scientifically correct. A number occurring in a cited sentence does not alone
prove its meaning; the source review and semantic matching remain fallible LLM
steps. Unparsed assertions and unsupported statistical forms remain unverified.
Qualitative paraphrases can also produce conservative evidence gaps.

The table covers supplied evidence, which may be a retrieved excerpt. It does not
claim complete paper coverage. Additional extraction/matching calls also increase
local CPU latency and can exhaust an overall comparison-trial timeout.

The current local model therefore has **not** passed end-to-end validation for
this stricter pipeline. Use the existing `--critic-model` / `--judge-model` options
to evaluate a different verification model, and rerun the live diagnostic before
relying on a full comparison. Keep the validators enabled; accepting these
rejected rows would conceal the provenance errors.

See [the implementation guide](RESULT_VERIFICATION.md) for schema fields, artifacts,
caching, retry limits and diagnostic commands.
