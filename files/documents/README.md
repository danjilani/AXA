# Paper-to-thread reference corpus

Downloaded for the EE599 agentic RAG project on October 29, 2026 (America/Los_Angeles).

Each study has `paper/`, `supplementary/`, and `tweets/` subfolders, plus a source manifest.

| Study | Paper formats | Supplements saved | Archived posts | Thread images |
|---|---|---|---|---|
| [PEPTIC](PEPTIC/README.md) | PDF, HTML, text | 0 of 3 | 28 | 0 |
| [VITAMINS](VITAMINS/README.md) | HTML, text | 4 of 4 | 25 | 14 |
| [ANDROMEDA-SHOCK-2](ADROMEDA-SHOCK-2/README.md) | HTML, text | 4 of 4 | 10 | 6 |

## Access limitations

PEPTIC's three supplements could not be downloaded: PMC returned a download challenge, and JAMA access was blocked. Their titles and direct source links are recorded in `PEPTIC/supplementary/README.md` and `PEPTIC/sources.json`.

The VITAMINS and ANDROMEDA-SHOCK-2 papers are saved as complete PMC HTML and extracted text; original paper PDFs were not available through the accessible download endpoints. HTML snapshots can reference remote styles and paper figures. The extracted text is available offline; it does not include OCR of figures. Tweet images are saved locally and embedded in `thread.md`.

## Reference provenance

- PEPTIC: Paul Young (@DogICUma), corresponding author.
- VITAMINS: Jeremy Faust (@jeremyfaust), independent commentator, not a paper author.
- ANDROMEDA-SHOCK-2: Ross Prager (@ross_prager), trial-author status not verified.

Threads were archived from Thread Reader, with original X post URLs retained. These are not authenticated X API exports and do not include engagement metrics, full reply conversations, videos, or linked external articles. Archive closing mentions/unroll requests are retained and should be excluded from scientific content scoring. Images have not been transcribed.

## Use in the project

Index `paper/` and, if your experiment permits it, `supplementary/` for generation. Keep `tweets/` hidden from the generating agent and reserve it for evaluation. Do not index the entire `documents/` directory without filtering paths.

Original copyrights remain with the publishers and post authors. The manifests record provenance, not a grant of redistribution or training rights.
