# Submitted evaluation corpus

The minimal corpus contains six main-paper texts, six human-reference threads,
source manifests, and the fixed eight-post Codex baselines. This is enough for
fresh-clone offline tests and new main-paper comparison runs.

- `PEPTIC`, `VITAMINS`, `ADROMEDA-SHOCK-2`, `PREOXI`, `PREVENT`, `CHALLENGE`:
  `paper/paper.txt`, `tweets/tweets.json`, original provenance in `sources.json`.
- `codex_tweets/eight_post_threads/<case>/`: fixed thread state, numbered Markdown,
  source/content hashes and authoring provenance. Codex contributes K=1 per paper.
- Three older single-post Codex references are retained for the legacy
  `AXA_eval.py` selected-post similarity tool, not the final comparison.

The historical ANDROMEDA directory spelling is `ADROMEDA-SHOCK-2`.
Reference threads are kept out of the writer's retrieval corpus. PEPTIC is a
previously used development case; inspected/debugged cases are not untouched holdouts.
The human references include independent commentators, not exclusively trial authors.
See the final report for paper DOIs and original X thread links.

Raw PDFs, duplicate HTML, supplementary downloads and tweet media are excluded from
this minimal submission. Original manifests/per-paper notes describe those original
acquisitions and may list files not shipped here. Text extraction artifacts can
remain in paper text. Use the browser to supply a PDF or supplements of your own;
image-only PDFs require OCR. Do not silently substitute a different version when
comparing against the supplied source hashes.
