# Isolated result repair: implementation and tests

Date: 2026-11-28. This change addresses the failures in `comparison-fact-check3`.
Historical comparison artifacts have not been changed or rescored.

## Changes

- Source extraction now requests at most four rows per batch of approximately
  3,000 characters, plus at most 1,200 characters of shared definitions. Existing
  oversized sentence/excerpt identities are preserved rather than truncated.
- Each candidate is validated, repaired and source-reviewed separately. One bad
  row no longer discards approved siblings or later source batches.
- Python generates the repair allowlist and JSON schema. Citation-only repairs
  can change IDs only. A numeric value absent from all available source text may
  be corrected at its own dotted field path. Statistic repairs freeze context;
  context repairs freeze results. Patches cannot edit neighboring rows/fields.
- Every patch must pass full source validation and independent source review.
  Each row has at most three repair calls. Review-schema exhaustion does not
  trigger another nested set of source-repair retries.
- Unrepairable rows remain unresolved or explicitly untrusted. Partial tables
  retain approved rows, rejected objects, errors and review history. Completed
  partial tables with approved rows are cached with their gaps intact; empty
  failed extractions and transport errors are not cached.
- Exhausted structured-claim extraction/matching retries inside the production
  audit become explicit evidence gaps with science score caps and correction
  feedback. Existing semantic-audit findings are preserved. Direct diagnostics
  still raise errors so model failures remain visible.
- Comparison error files now serialize wrapped `ResultVerificationError`
  corrections, rejected output and retry history instead of looking only for
  SDK-style `llm_output` attributes.

## Automated tests

**504 passed, 0 failures, 0 errors, 0 skipped, in 90.72 seconds**, using the
project's Python **3.13.5** environment. One existing `langchain-community`
deprecation warning remains. This includes **27 new regression cases** in
`files/tests/test_isolated_result_repairs.py`.

The new cases cover the actual timing-citation and median-as-rate failure shapes,
malformed siblings, bounded repairs, malicious extra fields, immutable numeric
values in citation repairs, isolated numeric-leaf correction, rejected reviewer
outputs, partial-table caching, later batches after envelope failure, failure
diagnostics and science score caps. An actual LangGraph test injects a structured
claim error, confirms the critic continues, then verifies the corrected draft.

Run from `files/`:

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider --basetemp=evaluation_results/pytest-isolated-repairs-release --junitxml=evaluation_results/isolated-result-repair-tests-release.xml -o junit_family=legacy
```

[JUnit report](files/evaluation_results/isolated-result-repair-tests-release.xml).

## Real local model checks

These are separate from scripted software tests. Both use real `axa-local`
requests at temperature 0; inputs, outputs and token usage are retained.

### Fresh PREOXI primary-result extraction

**Source-table repair passed.** The extractor initially omitted the definition
sentence supplying the two-minute window from each row's citation selection.
Two ID-only repairs added the supporting sentence without changing the numeric
values or timing text. Both rows passed source review:

| Result | Verified table values |
|---|---|
| Primary hypoxemia rates | NIV 9.1% (57/624), oxygen mask 18.5% (118/637) |
| Risk difference | -9.4 percentage points; 95% CI -13.2 to -5.6; P<0.001 |
| Assessment period | Induction through two minutes after intubation |

The source phase took approximately 112 seconds. **The complete claim diagnostic
did not pass:** the local model subsequently represented the negative risk
difference as an event percentage. Four attempts failed. No claim verdicts were
completed; none should be counted as a pass. The full diagnostic took 384.8 seconds.

The production audit's handling of this error as an evidence gap, rather than a
whole-critic crash, is covered by the automated audit and actual-graph tests.

[Source table](files/evaluation_results/isolated-repairs-live/preoxi_primary/result_table.json),
[diagnostic report](files/evaluation_results/isolated-repairs-live/report.md),
[actual model calls](files/evaluation_results/isolated-repairs-live/model_calls.jsonl).

### Live median repair with an injected fault

**Passed in 30.6 seconds.** The initial erroneous event-rate row was deliberately
seeded from the PREOXI failure pattern. The repair and independent source review
were live LLM calls using the original paper excerpt. The following comparisons
use explicitly curated Python assertions, not LLM claim extractions:

| Assertion | Expected behavior | Outcome |
|---|---|---|
| Correct median 99% versus 97% | No mismatch | Passed |
| Same values called success rates | Statistic-type mismatch | Passed |
| Same values called means | Summary-statistic mismatch | Passed |
| Group values swapped | Group/value mismatches | Passed |

Run from `files/`, with a new output directory:

```powershell
.\.venv\Scripts\python.exe -B validate_result_repairs.py --output evaluation_results/median-repair-new
```

[Live repair report](files/evaluation_results/isolated-median-repair-live/report.md),
[repaired/source-reviewed row](files/evaluation_results/isolated-median-repair-live/row.json),
[seeded fault](files/evaluation_results/isolated-median-repair-live/seeded_fault.json),
[actual model calls](files/evaluation_results/isolated-median-repair-live/model_calls.jsonl).

## Limits

These results verify the isolated repair behavior and show that both observed
source-table failure patterns can be repaired by the local model. They do not
establish reliable automatic claim extraction, complete paper coverage, or a
successful full held-out comparison. A table's `complete` status refers to its
extracted candidates, not proof that every source result was found. Source review
and semantic matching remain fallible. Unverified claims retain score caps;
errors are never counted as passes.
