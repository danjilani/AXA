# Development evaluation results — 26 November 2026

| Run | Result | Pytest elapsed time | Interpretation |
|---|---|---|---|
| Twenty requested cases, default mode | 20 passed | 6.41 seconds | Scripted model/control cases, real MCP/retrieval/SQLite/export where specified |
| Full regression suite | 227 passed | 31.38 seconds | Existing tests plus the twenty cases |
| Case 18 against `results/peptic_reviewer2` | 1 failed, 19 deselected | 1.93 seconds | Historical actual-model output fails the fixed PEPTIC coverage rule |

Each run emitted the existing `langchain-community` deprecation warning. No fresh
model generation or hosted API calls were made: live model token usage and model
API cost for these test executions were zero. Pytest elapsed times are not model
generation timings. The optional actual-verifier mode was not executed here.

## Historical PEPTIC output

| Required coverage | Observed |
|---|---|
| Mortality rates 18.3% and 17.5% | Present |
| P=.054 with nonsignificant interpretation | Present |
| Bleeding rates 1.3% and 1.8% | Missing |
| Crossover figures 4.1% and 20.1% | Missing |

The coverage test correctly fails this selected output. This is an archived
development run, not a fresh run of the latest implementation. Neither the failed
coverage screen nor the twenty scripted passes establishes current end-to-end
scientific accuracy. The lexical screen is also not a complete factuality grader.

JUnit evidence is saved locally in:

- `files/evaluation_results/final_cases_offline.xml`
- `files/evaluation_results/final_case18_actual_peptic.xml`

See [FINAL_EVALUATION.md](FINAL_EVALUATION.md) for commands, inputs, and PASS rules.
These results are single executions, not pass@3/pass^3 estimates or the required
controlled baseline/v1/final model comparison. The development cases have been
used during implementation; five unfamiliar held-out cases still need to be
reserved. Result XML files and the archived output may require explicit packaging
for submission because generated result directories are ignored by Git.
