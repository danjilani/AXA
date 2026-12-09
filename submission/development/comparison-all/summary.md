# AXA comparison

An attempt passes when its five-criterion mean is greater than or equal to the reference. Ties pass.

Observed pass@3: any win in the first 3 attempts; pass^3: all 3 win. Generation failures are losses; judge errors are unscorable.

Fixed Codex baselines supply one authored thread per paper and report k=1. They are not replicated to manufacture independent trials or pass@3/pass^3.

Judge: `axa-local`. Evidence budget: 32000 characters (0 means full paper). See evidence.json for exact coverage.

## Average scores (1–10)

Average attempts within each paper, then average scored papers equally. GT is scored once per paper. Failed/missing scores are excluded, never set to zero. Counts expose incomplete coverage; averages over different subsets are not directly comparable.

| System | Overall | Results relevance | Methodology | Organization | Clarity | Engagement | Scored threads | Scored / total papers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference (GT) | 7.08 | 7.40 | 6.40 | 8.20 | 7.20 | 6.20 | 5 | 5/5 |
| axa_final | 7.70 | 8.00 | 7.00 | 8.00 | 8.67 | 6.83 | 4 | 3/5 |
| v1 | 7.13 | 7.67 | 6.67 | 7.33 | 7.83 | 6.17 | 5 | 3/5 |
| codex_fullpaper | N/A | N/A | N/A | N/A | N/A | N/A | 0 | 0/5 |
| axa_no_critic | 7.65 | 7.92 | 6.92 | 8.58 | 8.00 | 6.83 | 12 | 4/5 |

## Average score by paper

| Paper | Reference (GT) | axa_final | v1 | codex_fullpaper | axa_no_critic |
|---|---:|---:|---:|---:|---:|
| vitamins | 6.80 | N/A | 7.20 | N/A | N/A |
| andromeda | 6.80 | N/A | 6.40 | N/A | 7.47 |
| preoxi | 7.20 | 7.50 | N/A | N/A | 7.53 |
| prevent | 6.80 | 7.80 | 7.80 | N/A | 7.80 |
| challenge | 7.80 | 7.80 | N/A | N/A | 7.80 |

## Available-draft quality (secondary)

Includes valid complete drafts retained after a critic/revision pipeline error. Those runs remain failures in the primary pass metrics. These scores do not establish pipeline success or factual correctness.

| System | Available-draft mean | Scored drafts | Scored / total papers |
|---|---:|---:|---:|
| axa_final | 7.70 | 4 | 3/5 |
| v1 | 7.13 | 5 | 3/5 |
| codex_fullpaper | N/A | 0 | 0/5 |
| axa_no_critic | 7.65 | 12 | 4/5 |

## Pass metrics

| System | k | Eligible / total cases | Wins / adjudicated attempts | pass@k | pass^k |
|---|---:|---:|---:|---:|---:|
| axa_final | 3 | 5/5 | 4/15 | 0.6 | 0.0 |
| v1 | 3 | 5/5 | 4/15 | 0.6 | 0.0 |
| codex_fullpaper | 3 | 5/5 | 0/15 | 0.0 | 0.0 |
| axa_no_critic | 3 | 5/5 | 12/15 | 0.8 | 0.8 |

Only eligible cases enter the macro average; missing/judge-error cases remain visible.

| Case | System | Attempt | AXA/baseline mean | Reference mean | Delta | Status | Win |
|---|---|---:|---:|---:|---:|---|---|
| vitamins | axa_final | 1 | None | 6.8 | None | generation_failed | False |
| vitamins | axa_final | 2 | None | 6.8 | None | generation_failed | False |
| vitamins | axa_final | 3 | None | 6.8 | None | generation_failed | False |
| vitamins | v1 | 1 | None | 6.8 | None | generation_failed | False |
| vitamins | v1 | 2 | None | 6.8 | None | generation_failed | False |
| vitamins | v1 | 3 | 7.2 | 6.8 | 0.4 | scored | True |
| vitamins | codex_fullpaper | 1 | None | 6.8 | None | generation_failed | False |
| vitamins | codex_fullpaper | 2 | None | 6.8 | None | generation_failed | False |
| vitamins | codex_fullpaper | 3 | None | 6.8 | None | generation_failed | False |
| vitamins | axa_no_critic | 1 | None | 6.8 | None | generation_failed | False |
| vitamins | axa_no_critic | 2 | None | 6.8 | None | generation_failed | False |
| vitamins | axa_no_critic | 3 | None | 6.8 | None | generation_failed | False |
| andromeda | axa_final | 1 | None | 6.8 | None | generation_failed | False |
| andromeda | axa_final | 2 | None | 6.8 | None | generation_failed | False |
| andromeda | axa_final | 3 | None | 6.8 | None | generation_failed | False |
| andromeda | v1 | 1 | 6.0 | 6.8 | -0.8 | scored | False |
| andromeda | v1 | 2 | 6.8 | 6.8 | 0.0 | scored | True |
| andromeda | v1 | 3 | None | 6.8 | None | generation_failed | False |
| andromeda | codex_fullpaper | 1 | None | 6.8 | None | generation_failed | False |
| andromeda | codex_fullpaper | 2 | None | 6.8 | None | generation_failed | False |
| andromeda | codex_fullpaper | 3 | None | 6.8 | None | generation_failed | False |
| andromeda | axa_no_critic | 1 | 7.8 | 6.8 | 1.0 | scored | True |
| andromeda | axa_no_critic | 2 | 6.8 | 6.8 | 0.0 | scored | True |
| andromeda | axa_no_critic | 3 | 7.8 | 6.8 | 1.0 | scored | True |
| preoxi | axa_final | 1 | 7.8 | 7.2 | 0.6 | scored | True |
| preoxi | axa_final | 2 | None | 7.2 | None | generation_failed | False |
| preoxi | axa_final | 3 | 7.2 | 7.2 | 0.0 | scored | True |
| preoxi | v1 | 1 | None | 7.2 | None | generation_failed | False |
| preoxi | v1 | 2 | None | 7.2 | None | generation_failed | False |
| preoxi | v1 | 3 | None | 7.2 | None | generation_failed | False |
| preoxi | codex_fullpaper | 1 | None | 7.2 | None | generation_failed | False |
| preoxi | codex_fullpaper | 2 | None | 7.2 | None | generation_failed | False |
| preoxi | codex_fullpaper | 3 | None | 7.2 | None | generation_failed | False |
| preoxi | axa_no_critic | 1 | 7.6 | 7.2 | 0.4 | scored | True |
| preoxi | axa_no_critic | 2 | 7.8 | 7.2 | 0.6 | scored | True |
| preoxi | axa_no_critic | 3 | 7.2 | 7.2 | 0.0 | scored | True |
| prevent | axa_final | 1 | 7.8 | 6.8 | 1.0 | scored | True |
| prevent | axa_final | 2 | None | 6.8 | None | generation_failed | False |
| prevent | axa_final | 3 | None | 6.8 | None | generation_failed | False |
| prevent | v1 | 1 | 7.8 | 6.8 | 1.0 | scored | True |
| prevent | v1 | 2 | None | 6.8 | None | generation_failed | False |
| prevent | v1 | 3 | 7.8 | 6.8 | 1.0 | scored | True |
| prevent | codex_fullpaper | 1 | None | 6.8 | None | generation_failed | False |
| prevent | codex_fullpaper | 2 | None | 6.8 | None | generation_failed | False |
| prevent | codex_fullpaper | 3 | None | 6.8 | None | generation_failed | False |
| prevent | axa_no_critic | 1 | 7.8 | 6.8 | 1.0 | scored | True |
| prevent | axa_no_critic | 2 | 7.8 | 6.8 | 1.0 | scored | True |
| prevent | axa_no_critic | 3 | 7.8 | 6.8 | 1.0 | scored | True |
| challenge | axa_final | 1 | None | 7.8 | None | generation_failed | False |
| challenge | axa_final | 2 | None | 7.8 | None | generation_failed | False |
| challenge | axa_final | 3 | 7.8 | 7.8 | 0.0 | scored | True |
| challenge | v1 | 1 | None | 7.8 | None | generation_failed | False |
| challenge | v1 | 2 | None | 7.8 | None | generation_failed | False |
| challenge | v1 | 3 | None | 7.8 | None | generation_failed | False |
| challenge | codex_fullpaper | 1 | None | 7.8 | None | generation_failed | False |
| challenge | codex_fullpaper | 2 | None | 7.8 | None | generation_failed | False |
| challenge | codex_fullpaper | 3 | None | 7.8 | None | generation_failed | False |
| challenge | axa_no_critic | 1 | 7.8 | 7.8 | 0.0 | scored | True |
| challenge | axa_no_critic | 2 | 7.8 | 7.8 | 0.0 | scored | True |
| challenge | axa_no_critic | 3 | 7.8 | 7.8 | 0.0 | scored | True |
