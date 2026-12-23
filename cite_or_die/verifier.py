from __future__ import annotations

import json
import re
from typing import Any

from .models import CitationCheck, Claim, Document, VerificationResult

MIN_QUOTE_CHARS = 12
MIN_QUOTE_WORDS = 3

_SMART_TRANS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": "'",
    "\u201d": "'",
    '"': "'",
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
})

_INLINE_CITE_RE = re.compile(
    r'^(?:[-*•]|\d+[.)])\s*(?P<stmt>.+?)\s*\[CITE:\s*(?P<doc>[A-Za-z0-9._-]+)#p(?P<page>\d+)\s*\|\s*"(?P<quote>[^"]+)"\s*\]\s*$'
)


def normalize_for_match(text: str) -> str:
    t = text.translate(_SMART_TRANS)
    t = re.sub(r"\s+", " ", t).strip()
    # Normalize PDFKit spacing artifacts around inner quotation marks (e.g. `, '` -> `,'`)
    t = re.sub(r"([,;:.!?])\s+'", r"\1'", t)
    t = re.sub(r"'\s+([,;:.!?])", r"'\1", t)
    return t


def _content_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[./:-][a-z0-9]+)*", normalize_for_match(text).lower())


def _extract_json_blob(raw: str) -> dict[str, Any] | None:
    stripped = raw.strip()
    # Try fenced json block first
    for m in re.finditer(r"```(?:json)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE):
        candidate = m.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and "claims" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    # Try outermost {...}
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(stripped[start : end + 1])
            if isinstance(obj, dict) and "claims" in obj:
                return obj
        except json.JSONDecodeError:
            pass
    return None


def parse_draft(raw: str) -> tuple[str, list[Claim], str | None]:
    """Parse structured JSON or inline [CITE: doc#pN | \"quote\"] bullets into Claims."""
    obj = _extract_json_blob(raw)
    if obj is not None:
        summary = str(obj.get("summary") or "").strip()
        raw_claims = obj.get("claims")
        if not isinstance(raw_claims, list):
            return summary, [], "JSON 'claims' field is not a list."
        claims: list[Claim] = []
        for idx, item in enumerate(raw_claims, start=1):
            if not isinstance(item, dict):
                continue
            stmt = str(item.get("statement") or item.get("claim") or "").strip()
            doc_id = str(item.get("doc_id") or item.get("doc") or "").strip()
            quote = str(item.get("quote") or "").strip()
            page_raw = item.get("page", 0)
            try:
                page = int(str(page_raw).lstrip("pP"))
            except ValueError:
                page = 0
            # Small local models occasionally copy "doc_id#p2" from headers into doc_id
            m_embed = re.match(r"^(?P<base>.+?)#p(?P<pg>\d+)$", doc_id, flags=re.IGNORECASE)
            if m_embed:
                doc_id = m_embed.group("base").strip()
                embed_page = int(m_embed.group("pg"))
                if page <= 0 or page == 1 and embed_page != 1:
                    page = embed_page
            if stmt or quote:
                claims.append(Claim(claim_id=idx, statement=stmt, doc_id=doc_id, page=page, quote=quote))
        if not claims:
            return summary, [], "No claims found in JSON payload."
        return summary, claims, None

    # Fallback: parse inline [CITE: doc#pN | "quote"] markdown bullets
    claims = []
    summary_lines: list[str] = []
    for line in raw.splitlines():
        m = _INLINE_CITE_RE.match(line.strip())
        if m:
            claims.append(
                Claim(
                    claim_id=len(claims) + 1,
                    statement=m.group("stmt").strip(),
                    doc_id=m.group("doc").strip(),
                    page=int(m.group("page")),
                    quote=m.group("quote").strip(),
                )
            )
        elif line.strip().lower().startswith("summary:"):
            summary_lines.append(line.strip()[len("summary:") :].strip())

    if claims:
        return " ".join(summary_lines).strip(), claims, None
    return "", [], "Could not parse any structured JSON claims or [CITE: doc#pN | \"quote\"] lines."


def _best_window_match(quote: str, page_text: str) -> tuple[float, str]:
    """Find highest token-Jaccard sliding window in page_text for surgical repair hints."""
    q_words = _content_words(quote)
    if not q_words:
        return 0.0, ""
    q_set = set(q_words)
    # Split page into sentence-like spans
    norm_page = normalize_for_match(page_text)
    tokens = norm_page.split(" ")
    if not tokens:
        return 0.0, ""
    win = max(len(q_words) + 4, 8)
    best_sim = 0.0
    best_excerpt = ""
    step = max(1, win // 3)
    for start in range(0, len(tokens), step):
        seg = " ".join(tokens[start : start + win])
        seg_set = set(_content_words(seg))
        if not seg_set:
            continue
        inter = len(q_set & seg_set)
        union = len(q_set | seg_set)
        sim = inter / union if union else 0.0
        if sim > best_sim:
            best_sim = sim
            best_excerpt = seg[:220]
    return best_sim, best_excerpt


def verify_claim(claim: Claim, doc_map: dict[str, Document]) -> CitationCheck:
    norm_quote = normalize_for_match(claim.quote)
    words = _content_words(norm_quote)
    if len(norm_quote) < MIN_QUOTE_CHARS or len(words) < MIN_QUOTE_WORDS:
        return CitationCheck(
            claim=claim,
            verified=False,
            status="SHORT_QUOTE",
            detail=(
                f"Quote too short ({len(norm_quote)} chars, {len(words)} words); "
                f"need >= {MIN_QUOTE_CHARS} chars and >= {MIN_QUOTE_WORDS} words verbatim from source."
            ),
        )

    doc = doc_map.get(claim.doc_id)
    if doc is None:
        known = ", ".join(sorted(doc_map))
        return CitationCheck(
            claim=claim,
            verified=False,
            status="MISSING_DOC",
            detail=f"Unknown doc_id '{claim.doc_id}'. Valid doc_ids: {known}.",
        )

    page_chunk = doc.get_page(claim.page)
    if page_chunk is None:
        return CitationCheck(
            claim=claim,
            verified=False,
            status="MISSING_PAGE",
            detail=f"Document '{claim.doc_id}' has pages 1..{doc.page_count}; page {claim.page} does not exist.",
        )

    norm_page = normalize_for_match(page_chunk.text)
    if norm_quote.lower() in norm_page.lower():
        return CitationCheck(
            claim=claim,
            verified=True,
            status="VERIFIED",
            detail=f"Exact verbatim match confirmed in [{claim.doc_id}#p{claim.page}].",
            matched_page=claim.page,
            best_similarity=1.0,
        )

    # Check if quote actually appears verbatim on another page of the same doc
    for other in doc.pages:
        if other.page == claim.page:
            continue
        if norm_quote.lower() in normalize_for_match(other.text).lower():
            return CitationCheck(
                claim=claim,
                verified=False,
                status="WRONG_PAGE",
                detail=(
                    f"Quote not on [{claim.doc_id}#p{claim.page}], "
                    f"but found verbatim on [{claim.doc_id}#p{other.page}]. Fix page number."
                ),
                matched_page=other.page,
                best_similarity=1.0,
            )

    sim, excerpt = _best_window_match(norm_quote, page_chunk.text)
    if sim >= 0.45:
        return CitationCheck(
            claim=claim,
            verified=False,
            status="PARAPHRASED",
            detail=(
                f"Quote appears paraphrased/altered on [{claim.doc_id}#p{claim.page}] "
                f"(similarity={sim:.2f}). Copy exact substring verbatim. Nearest text: \"{excerpt}\""
            ),
            best_similarity=sim,
            nearest_excerpt=excerpt,
        )

    return CitationCheck(
        claim=claim,
        verified=False,
        status="NOT_FOUND",
        detail=(
            f"Quote NOT found in [{claim.doc_id}#p{claim.page}] (best similarity={sim:.2f}). "
            f"Remove unsupported claim or cite exact verbatim text."
        ),
        best_similarity=sim,
        nearest_excerpt=excerpt,
    )


def verify_draft(
    raw_draft: str,
    docs: list[Document],
    *,
    min_claims: int = 3,
) -> VerificationResult:
    doc_map = {d.doc_id: d for d in docs}
    summary, claims, parse_error = parse_draft(raw_draft)
    if parse_error is not None or not claims:
        return VerificationResult(
            summary=summary,
            checks=(),
            total_claims=0,
            verified_claims=0,
            unverified_claims=0,
            precision=0.0,
            distinct_sources=0,
            score=0.0,
            passed=False,
            feedback=(
                f"PARSE ERROR: {parse_error}\n"
                'Return valid JSON: {"summary": "...", "claims": [{"statement": "...", "doc_id": "...", "page": 1, "quote": "exact verbatim text"}]}.'
            ),
            parse_error=parse_error,
        )

    checks = tuple(verify_claim(c, doc_map) for c in claims)
    total = len(checks)
    verified = sum(1 for c in checks if c.verified)
    unverified = total - verified
    precision = verified / total if total else 0.0
    distinct_sources = len({(c.claim.doc_id, c.claim.page) for c in checks if c.verified})

    # Composite score heavily rewards verified precision & penalizes any hallucination
    coverage_bonus = min(1.0, verified / max(1, min_claims))
    hallucination_penalty = 0.25 * unverified
    score = max(0.0, (0.65 * precision + 0.35 * coverage_bonus) - hallucination_penalty)
    passed = verified >= min_claims and unverified == 0

    lines: list[str] = [
        f"Verification: {verified}/{total} claims VERIFIED ({precision * 100:.1f}% precision), "
        f"{unverified} REJECTED, min_claims={min_claims}, score={score:.3f}."
    ]
    if verified < min_claims:
        lines.append(f"- COVERAGE GAP: Need at least {min_claims} distinct verified claims (currently {verified}).")
    for chk in checks:
        if not chk.verified:
            lines.append(
                f"- Claim #{chk.claim.claim_id} [{chk.status}] ({chk.claim.doc_id}#p{chk.claim.page}): {chk.detail}"
            )
    if passed:
        lines.append("ALL CLAIMS DETERMINISTICALLY VERIFIED.")

    return VerificationResult(
        summary=summary,
        checks=checks,
        total_claims=total,
        verified_claims=verified,
        unverified_claims=unverified,
        precision=precision,
        distinct_sources=distinct_sources,
        score=score,
        passed=passed,
        feedback="\n".join(lines),
        parse_error=None,
    )
