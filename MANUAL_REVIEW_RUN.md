# Provisional scoring with manual revision

Use `--manual-review` for a new run that returns a rating and leaves unresolved
issues for manual revision. This is an explicit score-only closeout protocol,
not successful completion of the fully automatic critic/revision architecture.

From `agentic_project_V1/files/`, with Ollama running:

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py run --output evaluation_results/comparison-manual-review2 --cases preoxi --systems axa_final axa_no_critic --attempts 1 --k 1 --manual-review
```

Use a **new output directory** for each new experiment. The mode is frozen in
`plan.json` and score-cache identities. Do not compare these scores directly with
earlier typed-verification runs or combine their pass metrics.

The mode:

- Generates a fresh draft, scores it once with the in-loop critic, and stops
  automatic correction/regeneration even if issues remain or the average is below 9.
- Defers independent sentence/result-table verification to manual review, avoiding
  its many extraction/review/repair requests. The critic and comparison judge still
  receive the supplied source evidence and must explain concerns.
- Keeps science criteria (`results_relevance`, `paper_methodology`) capped at 5
  pending manual verification. Organization, clarity and engagement retain their
  ordinary 1–10 scale. The reported average is provisional, not a quality approval.
- Uses the **same provisional judging policy for the reference and every system**.
- Preserves issues, suggested revisions, score caps, raw ratings, and the draft.
- Allows a complete draft to reach the independent judge even if its in-loop
  critic fails. The critic failure and `pipeline_success=false` remain recorded.
  A judge that cannot return valid scores is still an error; numbers are never fabricated.

## Full comparison, including PEPTIC

The default manifest now contains **PEPTIC, VITAMINS, ANDROMEDA-SHOCK-2, PREOXI,
PREVENT and CHALLENGE**. PEPTIC is a development case, not an untouched held-out
paper; the plan records this and the comparison summary displays a warning.

From `files/`, inspect the plan without making model calls:

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py plan --output evaluation_results/comparison-full-manual-review --attempts 3 --k 3 --manual-review
```

Then launch with the same settings:

```powershell
.\.venv\Scripts\python.exe -B AXA_compare.py run --output evaluation_results/comparison-full-manual-review --attempts 3 --k 3 --manual-review
```

The four systems are `axa_final`, `v1`, `codex_fullpaper`, and `axa_no_critic`.
There are **54 model-generated attempts and six fixed Codex imports**, with up to
66 independent judge ratings plus 18 in-loop critic assessments. AXA systems use
three attempts per paper for pass@3/pass^3. Each fixed Codex baseline has one
authored artifact and therefore reports only pass@1/pass^1. PEPTIC's fixed
eight-post baseline is included and source/content hashes are checked.

Preflight validates all six paper/reference pairs and all six fixed-baseline
hashes. The expanded offline suite passed **511 tests** in **43.22 seconds**.
The full plan has been prepared at
`files/evaluation_results/comparison-full-manual-review/plan.json`; generation
and scoring have not been started for that plan.

Expect many hours on the current CPU model: the two-system, one-paper smoke run
took about 21 minutes. This command retains provisional science-score caps and
leaves issues for manual revision. It does not run the automatic critic-correction
architecture. Keep the computer awake and Ollama running. Resume an interrupted
batch with the identical command; previously started incomplete attempts remain
failures, and recorded attempts are not silently regenerated.

Inspect:

| Artifact | Meaning |
|---|---|
| `summary.md` | Independent comparison scores and protocol warning |
| `preoxi/axa_final/1/manual_review.md` | In-loop rating, issues, suggested revisions and draft |
| `preoxi/axa_final/1/score.json` | Independent judge's five scores, caps and provisional metadata |
| `preoxi/axa_final/1/state.json` | Full saved draft and critic findings |
| `preoxi/axa_final/1/generation.json` | Completion, critic error if any, manual-review requirement |

The two systems can generate identical drafts when automatic corrections are
disabled. Such a comparison cannot establish the benefit of automatic critic
revision. One attempt supports only pass@1/pass^1, not pass@3/pass^3.

For a standalone generation run, `AXA.py --generate --article preoxi --manual-review`
uses the same score-once behavior. Existing behavior remains the default when the
flag is absent.

## Validation and example artifacts

The full offline suite passed **509 tests** (including five new manual-review
tests) in **42.79 seconds** on Python 3.13.5. Tests cover score caps, explicit
deferral, no automatic revision despite remaining issues, preservation of a
complete draft after critic failure, parser defaults and the saved scoring protocol.

[Test results](files/evaluation_results/manual-review-tests.xml).

The fresh example run is saved under
`files/evaluation_results/comparison-manual-review1/`:

- [Comparison summary](files/evaluation_results/comparison-manual-review1/summary.md)
- [AXA Final draft and reported issues](files/evaluation_results/comparison-manual-review1/preoxi/axa_final/1/manual_review.md)
- [Additional source-review notes](files/evaluation_results/comparison-manual-review1/manual_source_review.md)

The in-loop critic rating and independent comparison rating are separate model
assessments. Use the comparison summary for comparisons across systems.

The completed example produced the following independent comparison means:

| Thread | Provisional mean |
|---|---:|
| Reference | 6.2/10 |
| AXA Final, manual-review configuration | 6.2/10 |
| AXA without critic | 6.2/10 |

AXA Final's separate in-loop critic mean was 6.4/10. Its draft contains eight
posts and completed with `critic_loop_status=manual_review`, zero correction
rounds, and `manual_review_required=true`. The issues remain in the review file.
Each independent rating had results relevance 5, methodology 5, organization 7,
clarity 8 and engagement 6. These coarse, identical model ratings do not establish
equal factual accuracy. The source-review notes document errors still present
in AXA Final. Both systems' pass@1/pass^1 are 0 because ties are not wins.
