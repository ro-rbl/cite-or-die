from __future__ import annotations

import math
import re
from collections import Counter

from .models import Document, PageChunk

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "their", "them", "there",
    "these", "they", "this", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./:-][a-z0-9]+)*", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text) if len(t) >= 2 and t.lower() not in _STOPWORDS]


def retrieve_top_chunks(
    docs: list[Document],
    query: str,
    *,
    top_k: int = 8,
    max_total_chars: int = 18000,
) -> list[PageChunk]:
    """Deterministic BM25-lite lexical retriever over all ingested document pages."""
    all_chunks: list[PageChunk] = [chunk for doc in docs for chunk in doc.pages if chunk.text.strip()]
    if not all_chunks:
        return []

    q_tokens = tokenize(query)
    if not q_tokens:
        return all_chunks[:top_k]

    doc_tokens = [tokenize(c.text) for c in all_chunks]
    n_docs = len(all_chunks)
    avgdl = sum(len(toks) for toks in doc_tokens) / max(1, n_docs)

    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1

    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, int, PageChunk]] = []
    for idx, (chunk, toks) in enumerate(zip(all_chunks, doc_tokens)):
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for qt in q_tokens:
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            weight = 1.4 if any(ch.isdigit() for ch in qt) else 1.0
            score += weight * idf * (freq * (k1 + 1.0)) / max(1e-9, denom)
        # Small tie-breaker favoring earlier pages if scores tie
        scored.append((score, -idx, chunk))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    selected: list[PageChunk] = []
    used_chars = 0
    for score, _, chunk in scored:
        if len(selected) >= top_k:
            break
        if selected and used_chars + chunk.char_count > max_total_chars:
            continue
        selected.append(chunk)
        used_chars += chunk.char_count

    # Preserve deterministic reading order by (doc_id, page)
    selected.sort(key=lambda c: (c.doc_id, c.page))
    return selected


def format_evidence_context(chunks: list[PageChunk]) -> str:
    blocks: list[str] = []
    for chunk in chunks:
        header = f'=== SOURCE doc_id="{chunk.doc_id}" page={chunk.page} ==='
        blocks.append(f'{header}\n{chunk.text}\n=== END doc_id="{chunk.doc_id}" page={chunk.page} ===')
    return "\n\n".join(blocks)
