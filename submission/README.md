# Final submission evidence

Start with the [final report](../REPORT_FINAL.pdf) and [project README](../README.md).
The application, prompts, tests, six-paper corpus and fixed baselines are part of
the repository. This directory contains only the selected evaluation evidence
needed to inspect the report, rather than every development run.

| Item | Purpose |
|---|---|
| [Comparison summary](comparison/summary.md) | Quality scores, pass@K/pass^K and attempt status |
| [Usage summary](comparison/usage_summary.md) | Time/tokens per trial and averages |
| [Saved plan](comparison/plan.json) | Actual model aliases, limits, source hashes and protocol |
| `comparison/<paper>/reference_score.json`, `evidence.json` | Reference rating and shared judge evidence |
| `comparison/<paper>/<system>/<trial>/` | Available draft/state, score, status, usage, traces and rejected output |
| [Offline test results](offline-tests.xml) | Regression/case-suite execution for the cleaned submission |
| [Checksum manifest](manifest.json) | SHA-256 hashes of copied comparison evidence |

All 60 recorded attempts are retained, including failures. Fixed Codex baselines
have one artifact per paper. The snapshot does not include SQLite databases,
virtual environments, temporary MCP indexes, redundant v1 code snapshots,
browser-testing downloads, raw HTML/media, or unrelated historical experiments.
The frozen implementation is recoverable from the `v1` Git tag.

`comparison/` files are selected byte-for-byte copies from the historical
`comparison-full-manual-review` run. Absolute source paths in historical records
describe that original machine. The paths are not instructions to access that
machine; new experiments use the corpus in the current checkout. Existing scores
were not regenerated during packaging. Source IDs, failures, timings and recorded
usage remain inspectable. Personal writing-memory databases are not included.

See [evaluation instructions](../docs/EVALUATION.md) to refresh a copy without
model calls or run a new experiment. To recopy artifacts from the original local
development run, use `files/prepare_submission.py`; a fresh clone already has the
curated snapshot and does not need to run that packaging helper.
