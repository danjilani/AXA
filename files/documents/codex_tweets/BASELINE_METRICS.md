# Codex baseline posts and measurements

Generated on November 6, 2026, by the Codex assistant in this conversation. The exact backend model identifier and sampling settings are not exposed here. Each linked file contains one original post under 280 Python characters. Nothing was posted to X.

| Paper | Post | Characters | Authoring elapsed seconds | Input tokens | Output tokens | Total tokens |
|---|---|---:|---:|---|---|---|
| PEPTIC | [Post](PEPTIC.md) | 240 | 14.672 | Unavailable | Unavailable | Unavailable |
| VITAMINS | [Post](VITAMINS.md) | 245 | 9.679 | Unavailable | Unavailable | Unavailable |
| ANDROMEDA-SHOCK-2 | [Post](ANDROMEDA-SHOCK-2.md) | 257 | 8.753 | Unavailable | Unavailable | Unavailable |

## Measurement method

Elapsed time was measured separately for each post using a wall-clock timer, from immediately before reading its local paper excerpts until its post file was saved. It includes tool execution, source inspection, reasoning, composition, and file-writing overhead. It is not isolated model inference latency and must not be directly compared with the Ollama inference durations. Initial project inspection and writing this metrics file are excluded.

- PEPTIC: 2026-11-06T16:14:01.731Z to 2026-11-06T16:14:16.414Z.
- VITAMINS: 2026-11-06T16:14:16.414Z to 2026-11-06T16:14:26.093Z.
- ANDROMEDA-SHOCK-2: 2026-11-06T16:14:26.093Z to 2026-11-06T16:14:34.846Z.

Exact input, output, reasoning, and cached-token counts are unavailable because this chat does not provide per-paper usage telemetry. This conversation also shares context across papers, so an independent per-paper token attribution cannot be reconstructed. No token counts or API costs have been invented. No separate model API request was made for these posts; the cost of this chat is not exposed. Reproduce measured model tokens and latency later using a standalone model/API baseline runner.

## Sources and access

These posts were composed from the papers' local Key Points and Abstract/Results excerpts. They were not produced by running AXA, hybrid retrieval, or the revision loop. Supplementary documents and archived reference threads were not opened for this baseline-writing step. The assistant did have earlier project/conversation context, including the previous PEPTIC failure analysis; this is not a blinded comparison.

- PEPTIC: [local paper](../PEPTIC/paper/paper.txt), Key Points and Abstract, especially lines 173–194; [published article](https://doi.org/10.1001/jama.2019.22190). The post distinguishes the nonsignificant mortality result from the secondary bleeding result and names medication crossover as a limitation.
- VITAMINS: [local paper](../VITAMINS/paper/paper.txt), Key Points and Abstract, lines 199–220; [published article](https://doi.org/10.1001/jama.2019.22176). The post reports randomized enrollment, treatment comparison, primary outcome, medians, P value, and open-label design. The primary outcome was analyzed in 211 participants; 216 is randomized enrollment.
- ANDROMEDA-SHOCK-2: [local paper](../ADROMEDA-SHOCK-2/paper/paper.txt), Key Points and Abstract, lines 369–390; [published article](https://doi.org/10.1001/jama.2025.20402). The post identifies the hierarchical composite and its main driver; the win ratio does not establish a mortality benefit on its own. The existing source directory retains its original spelling.

## Evaluation use

Source snapshot SHA-256 hashes (of the local `paper.txt` bytes):

| Paper | SHA-256 |
|---|---|
| PEPTIC | `6dbfaa216635059fb6d7d158968d28b7d7a17425a244dda895c6f11d7df99937` |
| VITAMINS | `3dabddd57fe88b5a1bb025100eb5977514c5406f4f213c7461a50f333654ca4a` |
| ANDROMEDA-SHOCK-2 | `00352b0e740a17eae669880120041d4d38a2f50cc0e7ee927fe0e21fb42ff687` |

These are saved assistant-written baseline examples, not author-written ground truth and not results from a reproducible standalone baseline experiment. They are single posts rather than AXA's potential eight-post threads; use the same output budget when making a scored comparison, or explicitly report that difference. Do not use these examples or reference tweets as retrieval input. `get_fps()` currently selects only each study's paper and supplementary PDFs, so it excludes this folder.

`../../AXA_test.py` contains ten deterministic offline component/workflow cases. Passing them does not establish factual quality with a real model or satisfy the course's full actual-model evaluation requirement.

