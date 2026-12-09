# AXA comparison

**Development-case inclusion:** peptic. All-case averages include these previously used development papers and must not be described as untouched held-out performance.

**Provisional manual-review protocol (manual-review-one-pass-v1).** Current AXA is scored once without automatic critic corrections. Independent verification is deferred for ALL systems and the reference. Scientific criteria are capped at 5 pending manual verification; unresolved issues do not prevent a rating. These scores are not directly comparable with typed-verifier runs.

An attempt passes when its five-criterion mean is greater than or equal to the reference. Ties pass.

Observed pass@3: any win in the first 3 attempts; pass^3: all 3 win. Generation failures are losses; judge errors are unscorable.

Fixed Codex baselines supply one authored thread per paper and report k=1. They are not replicated to manufacture independent trials or pass@3/pass^3.

Judge: `axa-local`. Evidence budget: 32000 characters (0 means full paper). See evidence.json for exact coverage.

## Average scores (1–10)

Average attempts within each paper, then average scored papers equally. GT is scored once per paper. Failed/missing scores are excluded, never set to zero. Counts expose incomplete coverage; averages over different subsets are not directly comparable.

| System | Overall | Results relevance | Methodology | Organization | Clarity | Engagement | Scored threads | Scored / total papers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference (GT) | 5.97 | 4.83 | 5.00 | 6.50 | 7.50 | 6.00 | 6 | 6/6 |
| axa_final | 6.01 | 5.00 | 5.00 | 6.73 | 7.33 | 6.00 | 15 | 5/6 |
| v1 | 5.90 | 5.00 | 5.00 | 6.88 | 6.75 | 5.88 | 7 | 4/6 |
| codex_fullpaper | 6.00 | 5.00 | 5.00 | 6.67 | 7.17 | 6.17 | 6 | 6/6 |
| axa_no_critic | 6.00 | 5.00 | 5.00 | 6.80 | 7.40 | 5.80 | 15 | 5/6 |

## Average score by paper

| Paper | Reference (GT) | axa_final | v1 | codex_fullpaper | axa_no_critic |
|---|---:|---:|---:|---:|---:|
| peptic | 5.20 | 5.73 | 5.80 | 5.80 | 5.60 |
| vitamins | 5.80 | N/A | N/A | 6.20 | N/A |
| andromeda | 6.20 | 6.00 | 5.80 | 6.40 | 6.20 |
| preoxi | 6.20 | 6.27 | 5.80 | 5.40 | 6.20 |
| prevent | 6.20 | 6.20 | 6.20 | 6.20 | 6.20 |
| challenge | 6.20 | 5.87 | N/A | 6.00 | 5.80 |

## Available-draft quality (secondary)

Includes valid complete drafts retained after a critic/revision pipeline error. Those runs remain failures in the primary pass metrics. These scores do not establish pipeline success or factual correctness.

| System | Available-draft mean | Scored drafts | Scored / total papers |
|---|---:|---:|---:|
| axa_final | 6.01 | 15 | 5/6 |
| v1 | 5.90 | 7 | 4/6 |
| codex_fullpaper | 6.00 | 6 | 6/6 |
| axa_no_critic | 6.00 | 15 | 5/6 |

## Pass metrics

| System | k | Eligible / total cases | Wins / adjudicated attempts | pass@k | pass^k |
|---|---:|---:|---:|---:|---:|
| axa_final | 3 | 6/6 | 11/18 | 0.8333333333333334 | 0.5 |
| v1 | 3 | 6/6 | 5/18 | 0.5 | 0.0 |
| codex_fullpaper | 1 | 6/6 | 4/6 | 0.6666666666666666 | 0.6666666666666666 |
| axa_no_critic | 3 | 6/6 | 12/18 | 0.6666666666666666 | 0.6666666666666666 |

Only eligible cases enter the macro average; missing/judge-error cases remain visible.

| Case | System | Attempt | AXA/baseline mean | Reference mean | Delta | Status | Win |
|---|---|---:|---:|---:|---:|---|---|
| peptic | axa_final | 1 | 5.8 | 5.2 | 0.6 | scored | True |
| peptic | axa_final | 2 | 5.8 | 5.2 | 0.6 | scored | True |
| peptic | axa_final | 3 | 5.6 | 5.2 | 0.4 | scored | True |
| peptic | v1 | 1 | 5.8 | 5.2 | 0.6 | scored | True |
| peptic | v1 | 2 | 5.8 | 5.2 | 0.6 | scored | True |
| peptic | v1 | 3 | None | 5.2 | None | generation_failed | False |
| peptic | codex_fullpaper | 1 | 5.8 | 5.2 | 0.6 | scored | True |
| peptic | axa_no_critic | 1 | 5.6 | 5.2 | 0.4 | scored | True |
| peptic | axa_no_critic | 2 | 5.6 | 5.2 | 0.4 | scored | True |
| peptic | axa_no_critic | 3 | 5.6 | 5.2 | 0.4 | scored | True |
| vitamins | axa_final | 1 | None | 5.8 | None | generation_failed | False |
| vitamins | axa_final | 2 | None | 5.8 | None | generation_failed | False |
| vitamins | axa_final | 3 | None | 5.8 | None | generation_failed | False |
| vitamins | v1 | 1 | None | 5.8 | None | generation_failed | False |
| vitamins | v1 | 2 | None | 5.8 | None | generation_failed | False |
| vitamins | v1 | 3 | None | 5.8 | None | generation_failed | False |
| vitamins | codex_fullpaper | 1 | 6.2 | 5.8 | 0.4 | scored | True |
| vitamins | axa_no_critic | 1 | None | 5.8 | None | generation_failed | False |
| vitamins | axa_no_critic | 2 | None | 5.8 | None | generation_failed | False |
| vitamins | axa_no_critic | 3 | None | 5.8 | None | generation_failed | False |
| andromeda | axa_final | 1 | 6.0 | 6.2 | -0.2 | scored | False |
| andromeda | axa_final | 2 | 5.8 | 6.2 | -0.4 | scored | False |
| andromeda | axa_final | 3 | 6.2 | 6.2 | 0.0 | scored | True |
| andromeda | v1 | 1 | 5.8 | 6.2 | -0.4 | scored | False |
| andromeda | v1 | 2 | None | 6.2 | None | generation_failed | False |
| andromeda | v1 | 3 | None | 6.2 | None | generation_failed | False |
| andromeda | codex_fullpaper | 1 | 6.4 | 6.2 | 0.2 | scored | True |
| andromeda | axa_no_critic | 1 | 6.2 | 6.2 | 0.0 | scored | True |
| andromeda | axa_no_critic | 2 | 6.2 | 6.2 | 0.0 | scored | True |
| andromeda | axa_no_critic | 3 | 6.2 | 6.2 | 0.0 | scored | True |
| preoxi | axa_final | 1 | 6.2 | 6.2 | 0.0 | scored | True |
| preoxi | axa_final | 2 | 6.4 | 6.2 | 0.2 | scored | True |
| preoxi | axa_final | 3 | 6.2 | 6.2 | 0.0 | scored | True |
| preoxi | v1 | 1 | 6.2 | 6.2 | 0.0 | scored | True |
| preoxi | v1 | 2 | 5.4 | 6.2 | -0.8 | scored | False |
| preoxi | v1 | 3 | None | 6.2 | None | generation_failed | False |
| preoxi | codex_fullpaper | 1 | 5.4 | 6.2 | -0.8 | scored | False |
| preoxi | axa_no_critic | 1 | 6.2 | 6.2 | 0.0 | scored | True |
| preoxi | axa_no_critic | 2 | 6.2 | 6.2 | 0.0 | scored | True |
| preoxi | axa_no_critic | 3 | 6.2 | 6.2 | 0.0 | scored | True |
| prevent | axa_final | 1 | 6.2 | 6.2 | 0.0 | scored | True |
| prevent | axa_final | 2 | 6.2 | 6.2 | 0.0 | scored | True |
| prevent | axa_final | 3 | 6.2 | 6.2 | 0.0 | scored | True |
| prevent | v1 | 1 | 6.2 | 6.2 | 0.0 | scored | True |
| prevent | v1 | 2 | None | 6.2 | None | generation_failed | False |
| prevent | v1 | 3 | 6.2 | 6.2 | 0.0 | scored | True |
| prevent | codex_fullpaper | 1 | 6.2 | 6.2 | 0.0 | scored | True |
| prevent | axa_no_critic | 1 | 6.2 | 6.2 | 0.0 | scored | True |
| prevent | axa_no_critic | 2 | 6.2 | 6.2 | 0.0 | scored | True |
| prevent | axa_no_critic | 3 | 6.2 | 6.2 | 0.0 | scored | True |
| challenge | axa_final | 1 | 6.2 | 6.2 | 0.0 | scored | True |
| challenge | axa_final | 2 | 5.6 | 6.2 | -0.6 | scored | False |
| challenge | axa_final | 3 | 5.8 | 6.2 | -0.4 | scored | False |
| challenge | v1 | 1 | None | 6.2 | None | generation_failed | False |
| challenge | v1 | 2 | None | 6.2 | None | generation_failed | False |
| challenge | v1 | 3 | None | 6.2 | None | generation_failed | False |
| challenge | codex_fullpaper | 1 | 6.0 | 6.2 | -0.2 | scored | False |
| challenge | axa_no_critic | 1 | 5.8 | 6.2 | -0.4 | scored | False |
| challenge | axa_no_critic | 2 | 5.8 | 6.2 | -0.4 | scored | False |
| challenge | axa_no_critic | 3 | 5.8 | 6.2 | -0.4 | scored | False |
