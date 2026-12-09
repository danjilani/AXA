# Fixed Codex eight-post baselines

One authored thread per comparison paper. Each main paper was read in full from its local paper.txt. The original five reference threads were not opened during authorship. For PEPTIC, reference metadata and its first post were viewed while checking inputs; PEPTIC was already a development case. Earlier conversation context included dataset/results discussion, so these are context-exposed authored baselines, not fresh blind model trials. No RAG, automated critic or human revision loop was used. Mechanical formatting and length checks were applied.

The evaluator imports each thread once as codex_fullpaper. Only pass@1/pass^1 apply to that fixed artifact; re-importing it does not create independent samples. Existing references and historical comparison results are unchanged.

- [VITAMINS](vitamins/thread.md)
- [ADROMEDA-SHOCK-2](andromeda/thread.md)
- [PREOXI](preoxi/thread.md)
- [PREVENT](prevent/thread.md)
- [CHALLENGE](challenge/thread.md)
- [PEPTIC (development case)](peptic/thread.md)

See [authoring measurements](AUTHORING_METRICS.md) for timing and token availability.

Each folder contains the numbered thread.md, machine-readable state.json, and provenance.json with paper/content hashes. Old single-post files in the parent directory remain historical artifacts and are not selected by fixed mode.
