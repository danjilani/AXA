# Evaluation and saved results

Use the final report for interpretation. The committed evidence lives in
[`submission/comparison`](../submission/comparison), rather than the ignored
development-run directory under `files/evaluation_results`.

## Inspect the submitted experiment without running a model

- [Comparison scores and pass metrics](../submission/comparison/summary.md)
- [Time/token means and every trial](../submission/comparison/usage_summary.md)
- [Machine-readable scores](../submission/comparison/summary.json)
- [Trial usage CSV](../submission/comparison/usage_trials.csv)
- [Experiment configuration](../submission/comparison/plan.json)
- [Source excerpts supplied to the judge](../submission/comparison/peptic/evidence.json)
- [Successful run and trace](../submission/comparison/peptic/axa_final/1)
- [Failed VITAMINS run and rejected outputs](../submission/comparison/vitamins/axa_final/1)
- [Offline test results](../submission/offline-tests.xml)

Each paper has `reference_score.json` and `evidence.json`. Under
`<paper>/<architecture>/<attempt>/`, `generation.json` records success/failure and
elapsed time; `score.json` records the independent post-hoc rating; `state.json`
and `thread.md` preserve available outputs. `usage.jsonl` records generation-side
tokens; `model_calls.jsonl`, `error.json` and `validation_errors.jsonl` retain
available traces/rejected output. Failed runs may not have a score or final thread.

The snapshot includes all 60 attempts: 54 local generation attempts (three
architectures x three trials x six papers), plus six fixed Codex artifacts.
Generation failures are retained. The fixed baseline is K=1; it is not replicated
to manufacture three trials. Original absolute paths in saved provenance/plan
records describe the historical machine; new runs resolve the bundled corpus in
the current checkout.

## Offline tests

From `files`, with the environment installed:

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests AXA_final_test.py AXA_test.py -q -p no:cacheprovider --basetemp=.pytest-tmp-local
```

For only the [20 named development/control cases](EVALUATION_CASES.md):

```powershell
.\.venv\Scripts\python.exe -B -m pytest AXA_final_test.py -q -p no:cacheprovider --basetemp=.pytest-tmp-cases
```

These commands use scripted models where specified; no Ollama/API credentials are
needed. They still use actual retrieval, SQLite and MCP subprocesses in relevant
cases. Clone using Git, including the `v1` tag, for tests and comparisons involving
the frozen implementation. A ZIP without Git history cannot reconstruct `v1`.

## Refresh saved reports without generation or judging

Copy the immutable submission snapshot first. From `files`:

```powershell
New-Item -ItemType Directory -Path evaluation_results -Force | Out-Null
Copy-Item ../submission/comparison evaluation_results/report-copy -Recurse
.\.venv\Scripts\python.exe AXA_compare.py report --output evaluation_results/report-copy
.\.venv\Scripts\python.exe comparison_usage_report.py --output evaluation_results/report-copy
```

Use a new copy directory on subsequent refreshes. These commands recompute
presentation/aggregation from saved ratings; they do not fact-check or regenerate
them. Keep the committed snapshot unchanged so its checksum manifest remains valid.

## New actual-model experiment

Follow [model setup](../README_RUN.md) first. The `axa-local` and `axa-embed-cpu`
aliases must exist in the running local Ollama service. The CLI starts its MCP
workers automatically. The corpus and fixed eight-post baselines are bundled.

Start with one paper, one attempt, and a fresh output directory. From `files`:

```powershell
.\.venv\Scripts\python.exe AXA_compare.py plan --output evaluation_results/my-smoke --cases preoxi --systems axa_final axa_no_critic --attempts 1 --k 1 --manual-review
.\.venv\Scripts\python.exe AXA_compare.py run --output evaluation_results/my-smoke --cases preoxi --systems axa_final axa_no_critic --attempts 1 --k 1 --manual-review
```

The first command only prepares/checks a plan; the second performs inference and
judging. A fresh full comparison is considerably longer: 54 local generation
attempts plus reference/candidate judging and six fixed baseline imports:

```powershell
.\.venv\Scripts\python.exe AXA_compare.py run --output evaluation_results/my-full-comparison --attempts 3 --k 3 --manual-review
.\.venv\Scripts\python.exe comparison_usage_report.py --output evaluation_results/my-full-comparison
```

Use a new directory when configuration, code, corpus, or rubric changes. `run`
retains already recorded attempts; it does not replace failures with better runs.
The historical experiment and the current application code are different versions;
a rerun is a new experiment, not a guarantee of numerically identical outputs.

## Metric definitions and limitations

Each thread's score averages five 1-to-10 criteria. Score means average available
attempts within each paper and then weight scored papers equally. Failed
generations are excluded from quality means, not silently scored as zero.
A pass requires candidate mean **at least** the human-reference mean. Ties pass.
Observed pass@K means any of K attempts passes; pass^K means all K pass. Failures
count as failures; judge errors remain unscorable.

The submitted manual-review configuration defers independent factual verification,
caps relevance/methodology at 5, and disables automatic critic corrections. Its
effective composite ceiling is 8. Human review and writing memory are disabled
during independent comparison trials. The same local model alias generates and
judges, and the judge sees excerpts rather than guaranteed full-paper coverage.
Scores are provisional. PEPTIC and cases inspected during debugging must not be
described as untouched held-out data. See [methodology/history](COMPARISON_EVALUATION.md)
and the report for known failures.

`AXA_eval.py` is the earlier selected-post cosine-similarity experiment, not the
whole-thread evaluation used in the final report. Its tests and original Codex
single-post references are retained for reproducibility.
