# Comparison time and token usage

Times are seconds. Token counts are generation-side usage only; evaluation is separate.

- Failed trials are included wherever measurements exist. N/A means unavailable, never zero.
- Means give each measured trial equal weight. They exclude missing measurements.
- Generation time includes workflow overhead; it is not inference-only time.
- Fixed Codex baselines have authoring wall-clock time, which includes reading, reasoning and tools; it is separate from automated generation time. Their token counts are unavailable.
- Token sums cover calls with reported metadata. Calls that fail before reporting usage may consume unrecorded tokens.
- These totals describe saved artifacts, not necessarily all historical reruns or overall experiment wall-clock time.

## Averages by architecture

| System | Finished / trials | Generation s | Codex authoring s | Evaluation s | Input tokens | Output tokens | Total tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| axa_final | 15/18 | 278.00 | N/A | 235.03 | 14,086.06 | 1,499.39 | 15,585.44 |
| v1 | 7/18 | 191.32 | N/A | 291.45 | 9,798.89 | 799.56 | 10,598.44 |
| codex_fullpaper | 6/6 | N/A | 59.33 | 306.45 | N/A | N/A | N/A |
| axa_no_critic | 15/18 | 122.39 | N/A | 115.00 | 7,258.33 | 839.50 | 8,097.83 |

### Measurement coverage

| System | Generation times | Authoring times | Evaluation times | Token-bearing trials | Calls with total-token metadata / recorded calls |
|---|---:|---:|---:|---:|---:|
| axa_final | 18 | 0 | 15 | 18 | 75/75 |
| v1 | 18 | 0 | 7 | 18 | 84/84 |
| codex_fullpaper | 0 | 6 | 6 | 0 | 0/0 |
| axa_no_critic | 18 | 0 | 15 | 18 | 60/60 |

## Averages by paper and architecture

| Paper | System | Trials | Generation s | Codex authoring s | Evaluation s | Input tokens | Output tokens | Total tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| peptic | axa_final | 3 | 257.09 | N/A | 202.79 | 11,847.00 | 1,280.33 | 13,127.33 |
| peptic | v1 | 3 | 68.11 | N/A | 259.16 | 2,053.33 | 449.33 | 2,502.67 |
| peptic | codex_fullpaper | 1 | N/A | 70.00 | 226.99 | N/A | N/A | N/A |
| peptic | axa_no_critic | 3 | 69.20 | N/A | 73.22 | 4,091.00 | 517.00 | 4,608.00 |
| vitamins | axa_final | 3 | 394.47 | N/A | N/A | 20,842.00 | 2,502.33 | 23,344.33 |
| vitamins | v1 | 3 | 258.31 | N/A | N/A | 12,526.67 | 1,120.67 | 13,647.33 |
| vitamins | codex_fullpaper | 1 | N/A | 85.17 | 293.72 | N/A | N/A | N/A |
| vitamins | axa_no_critic | 3 | 385.10 | N/A | N/A | 20,947.00 | 2,490.00 | 23,437.00 |
| andromeda | axa_final | 3 | 254.84 | N/A | 247.42 | 12,489.67 | 1,376.33 | 13,866.00 |
| andromeda | v1 | 3 | 185.11 | N/A | 312.50 | 10,150.67 | 950.67 | 11,101.33 |
| andromeda | codex_fullpaper | 1 | N/A | 35.45 | 295.56 | N/A | N/A | N/A |
| andromeda | axa_no_critic | 3 | 76.94 | N/A | 116.52 | 4,482.00 | 564.00 | 5,046.00 |
| preoxi | axa_final | 3 | 252.89 | N/A | 230.10 | 13,620.00 | 1,245.00 | 14,865.00 |
| preoxi | v1 | 3 | 198.51 | N/A | 290.31 | 11,375.33 | 646.00 | 12,021.33 |
| preoxi | codex_fullpaper | 1 | N/A | 31.86 | 294.22 | N/A | N/A | N/A |
| preoxi | axa_no_critic | 3 | 69.34 | N/A | 119.58 | 4,887.00 | 490.00 | 5,377.00 |
| prevent | axa_final | 3 | 270.25 | N/A | 246.79 | 13,156.00 | 1,346.00 | 14,502.00 |
| prevent | v1 | 3 | 132.99 | N/A | 314.35 | 6,030.00 | 619.67 | 6,649.67 |
| prevent | codex_fullpaper | 1 | N/A | 103.88 | 362.79 | N/A | N/A | N/A |
| prevent | axa_no_critic | 3 | 70.62 | N/A | 105.12 | 4,511.00 | 527.00 | 5,038.00 |
| challenge | axa_final | 3 | 238.46 | N/A | 248.03 | 12,561.67 | 1,246.33 | 13,808.00 |
| challenge | v1 | 3 | 304.90 | N/A | N/A | 16,657.33 | 1,011.00 | 17,668.33 |
| challenge | codex_fullpaper | 1 | N/A | 29.61 | 365.41 | N/A | N/A | N/A |
| challenge | axa_no_critic | 3 | 63.11 | N/A | 160.57 | 4,632.00 | 449.00 | 5,081.00 |

## Individual trials

| Paper | System | Trial | Generation status | Generation s | Codex authoring s | Evaluation s | Input tokens | Output tokens | Total tokens |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| peptic | axa_final | 1 | finished | 336.22 | N/A | 260.36 | 11,871.00 | 1,259.00 | 13,130.00 |
| peptic | axa_final | 2 | finished | 257.64 | N/A | 274.84 | 11,835.00 | 1,287.00 | 13,122.00 |
| peptic | axa_final | 3 | finished | 177.42 | N/A | 73.17 | 11,835.00 | 1,295.00 | 13,130.00 |
| peptic | v1 | 1 | finished | 77.49 | N/A | 269.53 | 2,206.00 | 418.00 | 2,624.00 |
| peptic | v1 | 2 | finished | 71.66 | N/A | 248.80 | 1,977.00 | 492.00 | 2,469.00 |
| peptic | v1 | 3 | error | 55.19 | N/A | N/A | 1,977.00 | 438.00 | 2,415.00 |
| peptic | codex_fullpaper | 1 | finished | N/A | 70.00 | 226.99 | N/A | N/A | N/A |
| peptic | axa_no_critic | 1 | finished | 69.08 | N/A | 73.31 | 4,091.00 | 517.00 | 4,608.00 |
| peptic | axa_no_critic | 2 | finished | 69.35 | N/A | 73.13 | 4,091.00 | 517.00 | 4,608.00 |
| peptic | axa_no_critic | 3 | finished | 69.16 | N/A | 73.22 | 4,091.00 | 517.00 | 4,608.00 |
| vitamins | axa_final | 1 | error | 414.50 | N/A | N/A | 20,632.00 | 2,527.00 | 23,159.00 |
| vitamins | axa_final | 2 | error | 384.30 | N/A | N/A | 20,947.00 | 2,490.00 | 23,437.00 |
| vitamins | axa_final | 3 | error | 384.61 | N/A | N/A | 20,947.00 | 2,490.00 | 23,437.00 |
| vitamins | v1 | 1 | generation_failed | 207.42 | N/A | N/A | 11,886.00 | 787.00 | 12,673.00 |
| vitamins | v1 | 2 | generation_failed | 314.42 | N/A | N/A | 12,580.00 | 1,477.00 | 14,057.00 |
| vitamins | v1 | 3 | generation_failed | 253.08 | N/A | N/A | 13,114.00 | 1,098.00 | 14,212.00 |
| vitamins | codex_fullpaper | 1 | finished | N/A | 85.17 | 293.72 | N/A | N/A | N/A |
| vitamins | axa_no_critic | 1 | error | 383.88 | N/A | N/A | 20,947.00 | 2,490.00 | 23,437.00 |
| vitamins | axa_no_critic | 2 | error | 386.77 | N/A | N/A | 20,947.00 | 2,490.00 | 23,437.00 |
| vitamins | axa_no_critic | 3 | error | 384.66 | N/A | N/A | 20,947.00 | 2,490.00 | 23,437.00 |
| andromeda | axa_final | 1 | finished | 286.23 | N/A | 317.49 | 12,479.00 | 1,301.00 | 13,780.00 |
| andromeda | axa_final | 2 | finished | 271.42 | N/A | 308.19 | 12,495.00 | 1,343.00 | 13,838.00 |
| andromeda | axa_final | 3 | finished | 206.86 | N/A | 116.58 | 12,495.00 | 1,485.00 | 13,980.00 |
| andromeda | v1 | 1 | finished | 233.71 | N/A | 312.50 | 10,176.00 | 1,127.00 | 11,303.00 |
| andromeda | v1 | 2 | generation_failed | 180.63 | N/A | N/A | 10,138.00 | 863.00 | 11,001.00 |
| andromeda | v1 | 3 | generation_failed | 141.00 | N/A | N/A | 10,138.00 | 862.00 | 11,000.00 |
| andromeda | codex_fullpaper | 1 | finished | N/A | 35.45 | 295.56 | N/A | N/A | N/A |
| andromeda | axa_no_critic | 1 | finished | 76.95 | N/A | 116.59 | 4,482.00 | 564.00 | 5,046.00 |
| andromeda | axa_no_critic | 2 | finished | 76.83 | N/A | 116.51 | 4,482.00 | 564.00 | 5,046.00 |
| andromeda | axa_no_critic | 3 | finished | 77.05 | N/A | 116.46 | 4,482.00 | 564.00 | 5,046.00 |
| preoxi | axa_final | 1 | finished | 299.05 | N/A | 285.97 | 13,548.00 | 1,216.00 | 14,764.00 |
| preoxi | axa_final | 2 | finished | 279.31 | N/A | 284.87 | 13,656.00 | 1,257.00 | 14,913.00 |
| preoxi | axa_final | 3 | finished | 180.32 | N/A | 119.46 | 13,656.00 | 1,262.00 | 14,918.00 |
| preoxi | v1 | 1 | finished | 262.69 | N/A | 271.10 | 14,913.00 | 788.00 | 15,701.00 |
| preoxi | v1 | 2 | finished | 61.92 | N/A | 309.53 | 2,505.00 | 459.00 | 2,964.00 |
| preoxi | v1 | 3 | generation_failed | 270.92 | N/A | N/A | 16,708.00 | 691.00 | 17,399.00 |
| preoxi | codex_fullpaper | 1 | finished | N/A | 31.86 | 294.22 | N/A | N/A | N/A |
| preoxi | axa_no_critic | 1 | finished | 70.60 | N/A | 119.97 | 4,887.00 | 490.00 | 5,377.00 |
| preoxi | axa_no_critic | 2 | finished | 68.44 | N/A | 119.32 | 4,887.00 | 490.00 | 5,377.00 |
| preoxi | axa_no_critic | 3 | finished | 68.99 | N/A | 119.45 | 4,887.00 | 490.00 | 5,377.00 |
| prevent | axa_final | 1 | finished | 332.08 | N/A | 339.44 | 13,138.00 | 1,329.00 | 14,467.00 |
| prevent | axa_final | 2 | finished | 282.98 | N/A | 295.90 | 13,165.00 | 1,320.00 | 14,485.00 |
| prevent | axa_final | 3 | finished | 195.70 | N/A | 105.02 | 13,165.00 | 1,389.00 | 14,554.00 |
| prevent | v1 | 1 | finished | 87.41 | N/A | 305.65 | 2,429.00 | 499.00 | 2,928.00 |
| prevent | v1 | 2 | generation_failed | 238.59 | N/A | N/A | 13,232.00 | 780.00 | 14,012.00 |
| prevent | v1 | 3 | finished | 72.98 | N/A | 323.06 | 2,429.00 | 580.00 | 3,009.00 |
| prevent | codex_fullpaper | 1 | finished | N/A | 103.88 | 362.79 | N/A | N/A | N/A |
| prevent | axa_no_critic | 1 | finished | 70.78 | N/A | 105.46 | 4,511.00 | 527.00 | 5,038.00 |
| prevent | axa_no_critic | 2 | finished | 70.48 | N/A | 105.04 | 4,511.00 | 527.00 | 5,038.00 |
| prevent | axa_no_critic | 3 | finished | 70.60 | N/A | 104.85 | 4,511.00 | 527.00 | 5,038.00 |
| challenge | axa_final | 1 | finished | 266.85 | N/A | 271.17 | 12,523.00 | 1,138.00 | 13,661.00 |
| challenge | axa_final | 2 | finished | 249.39 | N/A | 312.82 | 12,581.00 | 1,184.00 | 13,765.00 |
| challenge | axa_final | 3 | finished | 199.14 | N/A | 160.10 | 12,581.00 | 1,417.00 | 13,998.00 |
| challenge | v1 | 1 | generation_failed | 265.66 | N/A | N/A | 16,282.00 | 606.00 | 16,888.00 |
| challenge | v1 | 2 | generation_failed | 312.32 | N/A | N/A | 16,932.00 | 1,020.00 | 17,952.00 |
| challenge | v1 | 3 | generation_failed | 336.73 | N/A | N/A | 16,758.00 | 1,407.00 | 18,165.00 |
| challenge | codex_fullpaper | 1 | finished | N/A | 29.61 | 365.41 | N/A | N/A | N/A |
| challenge | axa_no_critic | 1 | finished | 63.12 | N/A | 160.83 | 4,632.00 | 449.00 | 5,081.00 |
| challenge | axa_no_critic | 2 | finished | 62.78 | N/A | 160.56 | 4,632.00 | 449.00 | 5,081.00 |
| challenge | axa_no_critic | 3 | finished | 63.43 | N/A | 160.32 | 4,632.00 | 449.00 | 5,081.00 |

## Reference evaluation

| Paper | Evaluation seconds |
|---|---:|
| peptic | 363.55 |
| vitamins | 334.96 |
| andromeda | 344.28 |
| preoxi | 334.95 |
| prevent | 334.59 |
| challenge | 362.88 |

## Judge-log token totals

Whole judge log, including references and any historical/repeated calls; not attributable to individual trials.

Recorded calls: 49; input tokens: 579,541.00; output tokens: 35,695.00; total tokens: 615,236.00.

Raw trial data: `usage_trials.csv`. Full aggregates and observation counts: `usage_summary.json`.
