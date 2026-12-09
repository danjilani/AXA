# Typed study-result verification

For an explicit provisional score-only run that leaves issues for manual revision,
see [manual-review mode](EVALUATION.md). It defers the independent verifier
described below and labels/caps scores accordingly; it is not a verified pass.

The verifier now combines the existing source-sentence audit with a separate,
source-only result table. A real citation and matching numeric tokens are not
sufficient to verify an interpretation. The table layer can downgrade an older
audit's supported verdict; it cannot erase that audit's objections.

## Flow

1. Python splits the available evidence into source sentence IDs and exact spans.
2. The extractor receives source sentences **without the draft** and returns typed
   result rows. Batches contain approximately 3,000 source characters plus up to
   1,200 characters of shared definitions/context, with at most four result rows.
   A single pre-existing sentence/excerpt longer than that limit retains its exact
   identity rather than silently truncating its text.
3. The model selects the source sentence IDs for each row. Python enumerates
   every non-null context/result field and binds those IDs to each field, so the
   model cannot forget a field path or fabricate a citation manifest. Numbers
   must occur in that field's evidence. More specific field-level citations are
   also validated by the internal row validator when supplied programmatically.
   P-value operators must also match the cited text. Python attaches exact quotes.
4. Each candidate is validated and independently source-reviewed separately.
   Invalid rows do not discard their valid siblings. Python chooses a repair
   allowlist: citation-only repairs cannot edit values; numeric values absent from
   all supplied evidence may be corrected at their own leaf; statistic repairs
   freeze context; context repairs freeze results. Only allowed fields appear in
   the repair schema. Every patch undergoes full validation and source review.
   Each row gets at most three repair calls after its initial extraction. An
   exhausted review-schema retry is not followed by another nested retry cycle.
   Unrepairable rows and rejected outputs remain diagnostic/unresolved data, and
   cannot support or contradict a post. Approved rows remain usable.
5. A separate extraction receives **only the posts**, without source text or the
   answer table, and represents claims **as written**, in batches of three posts.
   A second call matches immutable claim IDs to source row IDs and judges endpoint
   alignment. Its schema cannot edit the extracted results, numbers or group names.
   Python rejects changed/invented numbers, changed p-value operators,
   invented IDs, omitted posts and omitted numeric values. Explicit thread numbering
   is excluded. Python computes unparsed numeric tokens; the model cannot suppress
   them. Unparsed numbers/claims remain unverified.
   In the critic/judge audit, exhausted structured-claim schema retries become
   explicit evidence gaps with rejected outputs, preserving semantic-audit findings
   and science score caps. They cannot silently approve a claim. Direct diagnostic
   calls retain strict exceptions so model failures remain measurable.
6. Python compares types, group/value associations, measurements, units, directions,
   intervals, p-value bounds, categories and analysis scopes. Explicit numeric
   endpoint thresholds and matching-unit time values are also compared when present.
   Model judgments for
   endpoint/population/timing alignment are recorded, not mistaken for Python proofs.
7. Source-backed conflicts feed the existing factual corrections, score caps and
   revise/regenerate loop. Missing evidence produces an evidence gap, not a fabricated
   contradiction. Revised drafts are checked again.

Both the in-loop critic and independent post-hoc comparison judge use this layer.

## Required fields versus optional information

Models reject extra fields, empty identities, invalid numeric types, infinities,
NaNs and structurally invalid combinations. Nullable annotations must still have
their keys present: omission is distinct from explicitly unknown/not asserted.

Every source row requires `context`, a discriminated `result`, and `evidence`.
Every context requires outcome, population, overall/subgroup/sensitivity/other/unclear
analysis scope, subgroup identity or null, outcome category, and timing.
Timing is one of three distinct objects: reported with description, not reported
with reason, or not applicable with reason. A subgroup analysis requires a subgroup;
other analysis scopes cannot silently carry a subgroup identity.

| Result kind | Required information | Nullable information |
|---|---|---|
| `event_rate` | Named groups; reported percent or event count/denominator for each | Either representation may be absent, but not both |
| `continuous` | Mean or median, unit, named group values | Dispersion, typed as SD/IQR/range |
| `effect` | Named effect measure, value, unit, intervention/reference direction, adjustment status | CI, p-value, adjustment description unless adjusted |
| `test_only` | Test target, comparison identity and p-value/operator | Test name |
| `qualitative` | Source-backed statement and explicit scope | None; numeric statements cannot use this as an escape hatch |
| `count` | Integer value and enrolled/analyzed/planned/interim/events/other count role | Group when the count is overall |

Ratios require unit `ratio` and nonnegative estimates/CI limits. Risk differences
require `percentage_points` or `proportion`. Adjusted effects require an adjustment
description, including explicitly unspecified covariates when that is all the source
provides. CI level and ordered bounds are mandatory when a CI is supplied. The level
is a percentage (`95`, never `0.95` for a 95% interval), constrained to confidence
levels actually stated in the supplied text. P-value
comparators are mandatory; impossible bounds and values outside [0,1] are rejected.

The first version deliberately makes no unreported arithmetic conversions. A
count-only source does not silently become a reported percentage; a p-value does
not become an effect size. Bounds are compared logically: `P<.001` can support
`P<.05`, but cannot support `P=.001`. Group order in a list is irrelevant; values
remain attached to named groups. Python maps a narrow set of unambiguous textual
group aliases without using numbers or group position; unresolved aliases are
evidence gaps. Unit comparisons preserve case-sensitive SI prefixes. No automatic rounding tolerance
or unit conversion is assumed.

## Artifacts and caching

The complete table and source review are retained in
`factuality_audit.result_table`; extracted claim records and Python comparisons
are in `factuality_audit.result_checks`. These appear in critic histories saved in
`state.json`/`critic.json` and post-hoc `score.json` or `retained_score.json`.
Field citations carry actual source text, parent chunk IDs and offsets.

Finished source tables are cached in memory by source hash, verifier version and
model instance, with a 16-entry bound. Draft changes with unchanged evidence reuse
the source table; claim checks always run again. A completed partial table with
approved rows is also cached with its gaps intact; empty failed extractions are
not cached. Changed source text or a different
model invalidates reuse. Transport failures are not cached. There is no persisted
model-client or credential cache. Resuming a process may require re-extraction.

Source/table/claim schema errors get at most three error-informed retries after
the initial attempt. Retry inputs include the rejected object, the validation
error and the original inputs; numeric citation errors identify the value, field
and selected IDs. Transport failures propagate as visible critic/judge errors;
they do not silently approve a draft. Critic request timeout remains separately
configurable with `--critic-timeout` (default 1,200 seconds); the comparison's
overall trial cap still applies.

## Tests and real-model diagnostics

See the [current repair test report](https://github.com/usc-agentic/ee599-designing-and-building-autonomous-ee599-agentic-applic-danjilani/blob/61cc8ef80656fa3c2649eacb1f167ac201afa2cd/ISOLATED_REPAIRS_TESTS.md) for regression and
live repair results, including the remaining local-model claim-extraction failure.

From `files/`:

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider --basetemp=evaluation_results/pytest-results tests/test_isolated_result_repairs.py tests/test_result_tables.py tests/test_sentence_verification.py tests/test_comparison.py
```

Offline tests use explicit golden extractions and scripted model responses to
exercise production validation and integration. They are not LLM accuracy measurements.

Run the separate real-model diagnostic with your running Ollama instance:

```powershell
.\.venv\Scripts\python.exe -B validate_result_tables.py --output evaluation_results/result-table-live
```

This uses exact excerpts from local PREOXI and CHALLENGE paper text and tests
correct claims plus deliberately wrong types, means/medians, group associations,
effect measures, CI limits and p-value comparators. It saves source excerpts,
actual prompts/responses/token usage, tables, individual comparisons and a report.
Select `--cases preoxi_median`, `preoxi_primary` or `challenge_survival` for a smaller
run. A new output directory is required so failed attempts remain inspectable.
`--source-table-dir` can reuse previously generated live tables after rechecking
their source hash, schema, quotations and reviews; the report records this provenance.

## Practical limits

This is an additional **fallible** verification layer. Semantic extraction and
the independent source review still use an LLM and may share errors. Python
proves structure, identity and explicit numerical comparisons, not medical truth.
Qualitative paraphrases and unresolved quantitative assertions are conservative
evidence gaps. Unsupported statistical forms are retained as unresolved rather
than forced into an incorrect type.
The six result kinds do not represent every protocol detail, dose or statistical
analysis. Those assertions still need the sentence audit and can remain unverified;
a green schema check alone never establishes scientific accuracy.

The table covers only supplied evidence. The in-loop critic uses its bounded
retrieved/section context; the comparison uses its configured evidence packet.
Source-only means no draft in the extraction prompt, not that evidence selection
has become independent of retrieval or covers the whole paper. Field citations
and a source reviewer can still overlook an incorrect endpoint/group association;
the live diagnostic is deliberately separate to expose those failures.

Additional extraction/review calls increase CPU latency, particularly with small
local models, and can exhaust a trial's overall timeout. Caching reduces repeated
source work, not the need to check each revised draft. Use new comparison folders
after the code/protocol change and retain historical results unchanged.

Table `status=complete` means its extracted candidates passed validation/review;
it does not establish exhaustive extraction of every result in the supplied text.
Partial tables include `unresolved`, `extraction_errors` and per-row review history.
Comparison judge-error files now serialize wrapped `ResultVerificationError`
corrections, including rejected output and retry history, rather than losing them
when an SDK-style `llm_output` attribute is absent.

The table extractor, source reviewer and claim matcher use the critic/judge client
supplied by their caller. Existing `AXA.py --critic-model MODEL_NAME` and
`AXA_compare.py --judge-model MODEL_NAME` options allow a separate verification
model without replacing the writer. A passing offline suite is not a reason to
skip the live diagnostic for that model.
