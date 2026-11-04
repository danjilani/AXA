# PEPTIC local hybrid trial: manual review

This is an actual model run, not simulated output. `thread.md` is the unedited generated draft; `state.json` includes the retrieved passages and per-post chunk references. No author-written reference thread was supplied to generation.

## Configuration and result

- Chat: Qwen2.5 7B (7.6B parameters), Q4_K_M, via the local `axa-local` Ollama alias.
- Embeddings: EmbeddingGemma (307.58M parameters), BF16, via `axa-embed-cpu`.
- Both aliases used CPU (`num_gpu=0`). The first GPU attempt failed with an unsupported CUDA PTX toolchain before producing a query.
- Hybrid retrieval: semantic similarity plus BM25, equal reciprocal-rank-fusion weights, top 5 per search.
- Input: local PEPTIC paper text and two supplementary PDFs. Chunk size 1000 characters, overlap 200.
- Temperature 0; 16,384-token chat context; maximum 3 drafting rounds; no chat-client retries.
- The completed retry took 176.6 seconds and stopped after 2 rounds because the model reported completion. Four model calls processed 5,703 input tokens and produced 889 output tokens (6,592 total). Earlier setup attempts partially warmed the model/prompt cache; this is not a cold-start timing benchmark.
- Local inference made no hosted model API requests. Download/install time is excluded from run timing.

## Findings

The generated result fails a basic key-point coverage check despite `complete=true`.

| Check | Observation |
|---|---|
| Primary mortality result | Missing: the paper reports 18.3% versus 17.5%, with P=.054; the difference did not reach statistical significance. |
| Secondary bleeding result | Missing: clinically important upper GI bleeding was 1.3% versus 1.8%. |
| Population and design | The draft identifies critically ill adults and treatment groups, but omits key detail about mechanical ventilation and ICU-level cluster crossover randomization. |
| Important limitation | Medication crossover, a limitation highlighted by the paper, is absent. |
| Sensitivity analysis accuracy | Post 7 says there was no variation in either the risk ratio or 95% CI. Its cited S101 says the point estimate did not vary, but CI endpoints varied by up to 0.01. The post overstates precision. |
| Completion decision | The reason was "All evidence has been used to support the draft." Using retrieved evidence does not establish coverage of the writing task. |
| Citation IDs | All referenced IDs exist in retrieved evidence. Valid IDs did not ensure faithful or complete claims. |

The paper evidence can be checked in `../../documents/PEPTIC/paper/paper.txt` (Abstract/Results and Discussion). The sensitivity-analysis passage is included directly in `state.json` as S101.

## Retrieval diagnosis

The two generated queries were:

1. `prespecified primary outcome of the study`
2. `prespecified primary outcome effect size and uncertainty`

The run collected S90, S14, S101, S2, M49, S18, S21, and S91: seven supplementary chunks and one main-paper chunk. These passages emphasize power calculations, analysis plans, adverse-event reporting rules, and even a table of contents. They do not supply the main numerical results the draft needs. The planner failed to make its second query specific enough to retrieve them, and the writer declared completion anyway.

This single case cannot establish that model size is the decisive limitation. Improve result-oriented retrieval and independently require the main results before accepting completion, then compare a larger model on the same source material, task, and retrieval budget. Keep this run as a failure example rather than silently replacing its output with an improved draft.

## Reproduce the CPU configuration

From `agentic_project_V1/files`, with Ollama running and the project environment active:

```powershell
ollama create axa-local -f Modelfile.ollama.cpu
ollama create axa-embed-cpu -f Modelfile.embedding.cpu
python run_local_trial.py --embedding-model axa-embed-cpu --output results/peptic_ollama_new_trial
```

The original failed attempts are preserved in neighboring result directories. One CPU setup attempt exposed missing environment forwarding to the MCP subprocess; the application now explicitly forwards relevant endpoint/key/embedding settings. Neither setup failure should be counted as a scientific-summary quality result.
