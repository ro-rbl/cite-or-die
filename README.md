# cite-or-die

**100% local, zero-dependency deep research over private PDFs & records — every factual claim MUST carry a deterministically verified verbatim quote (`[doc#pN]`), or it is rejected.**

Built directly on our empirical [`sleep-scale`](../sleep-scale) Exp 7 finding: pairing a fast small drafter (`qwen3:4b-instruct`, 2.5 GB) with **best-draft retention**, a **skeptical critic** (`qwen3:8b`), light `repeat_penalty=1.03`, and a **deterministic external verifier** crushes single-shot generation — with zero cloud uploads, zero `pip install`, and zero ungrounded hallucinations.

## How It Works

1. **Zero-dep Multi-Tier PDF & Text Ingestion (`cite_or_die/ingest.py`)** — Extracts page-anchored text from `.pdf` using a readability-ranked 3-tier pipeline (**macOS native `PDFKit`** via built-in `osascript`, **pure-Python `FlateDecode` + `/ToUnicode` CMap** parser with horizontal `Td` kerning support for Google Docs/Chrome PDFs, and **`pdftotext`** fallback on Linux), plus `.md`, `.txt`, `.csv`, and `.log`. Explicitly flags scanned/image-only PDFs (`0` extractable text chars).
2. **Deterministic Retrieval (`cite_or_die/retriever.py`)** — BM25-lite lexical scorer (with boost for exact dates/numbers/units) selects the top-K pages cleanly inside an 8k context window.
3. **Deterministic Quote-Verifier (`cite_or_die/verifier.py`)** — Parses JSON or inline `[CITE: doc#pN | "quote"]` claims and checks every quote character-for-character (whitespace & smart-quote normalized) against the cited document page. Flags:
   - `VERIFIED` — exact verbatim substring confirmed on `[doc#pN]`
   - `WRONG_PAGE` — quote exists verbatim on a *different* page (returns exact page number)
   - `PARAPHRASED` — high token overlap (`>= 0.45`) but altered wording (returns nearest raw excerpt)
   - `SHORT_QUOTE` — `< 12 chars` or `< 3 words` (prevents verifier gaming)
   - `NOT_FOUND` / `MISSING_DOC` / `MISSING_PAGE` — hallucinated or broken citation
4. **Exp 7 Best-Draft + Critic Loop (`cite_or_die/engine.py`)** — Never blindly discards the best draft; escalates to a skeptical critic on Round 3+, breaks duplicate loops (`dup_streak >= 2`), checkpoints every attempt with `flush()` + `fsync()`, guards `--out` with an exclusive `fcntl.flock` `.lock`, and outputs `dossier.md`, `dossier.html`, and `chart_progress.svg`.

![Demo Verification Progress SVG](examples/demo_chart.svg)

## Live Local Ollama Results (M4 MacBook Air, 24 GB)

Evaluated end-to-end on both a **real 4-page `FlateDecode`-compressed PDF contract** (`northstar_msa_2026.pdf`) and multi-page synthetic clinical records:

| Scenario | Config | Status | Verified Quotes | Tries | Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 4-page compressed PDF contract | `qwen3:4b-instruct + gemma4:12b critic` | **PASS** | **4/4 (100.0%)** | 1 | **27.9s** |
| 4-page compressed PDF contract | `qwen3:4b-instruct + qwen3:8b critic` | **PASS** | **4/4 (100.0%)** | 1 | **35.0s** |
| 4-page compressed PDF contract | `gemma4:12b` solo (`--no-think`) | **PASS** | **5/5 (100.0%)** | 3 *(1 critic)* | 313.2s |
| Multi-page clinical records | `gemma4:12b` solo (`--no-think`) | **PASS** | **4/4 (100.0%)** | 2 | 197.4s |
| Multi-page clinical records | `qwen3:4b-instruct + qwen3:8b critic` *(post `doc_id#pN` fix)* | **PASS** | **4/4 (100.0%)** | 1 | 72.0s |

## Quick Start

```bash
# 1. Run offline 3-round demo (hallucination rejection -> critic audit -> 4/4 verified)
python3 run.py demo

# 2. Inspect extracted pages from local PDFs or text folders
python3 run.py inspect examples/sample_records --snippets

# 3. Deterministically verify any draft file against local docs (100% offline)
python3 run.py verify --docs examples/sample_records --draft my_draft.json

# 4. Run live local Ollama research (4B drafter + 8B skeptical critic)
python3 run.py research \
  --docs examples/sample_records \
  --query "What abnormal lab results were found and what is the medication plan?" \
  --model qwen3:4b-instruct-2507-q4_K_M \
  --critic-model qwen3:8b \
  --out runs/my_dossier
```

## Running Tests

```bash
python3 -m unittest discover -s tests -t . -v
```

## Related Zero-Dep Local AI Tools
- **[sleep-scale](https://github.com/ro-rbl/sleep-scale)** — Local Ollama test-time compute scaling harness (20 Python tasks, 6 strategies, best-draft critic loop).
- **[think-trim](https://github.com/ro-rbl/think-trim)** — Quantify wasted `<think>` tokens across local reasoning models and compute tighter `num_predict` cutoffs.
- **[mcp-diet](https://github.com/ro-rbl/mcp-diet)** — Audit MCP server token-tax receipts, bloat/overlap flags, and context savings 100% locally.
- **License:** [MIT](LICENSE)
