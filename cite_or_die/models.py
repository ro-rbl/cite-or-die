from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PageChunk:
    doc_id: str
    source_path: str
    page: int
    text: str
    char_count: int


@dataclass(frozen=True)
class Document:
    doc_id: str
    source_path: str
    file_type: str
    pages: tuple[PageChunk, ...]

    @property
    def page_count(self) -> int:
        return len(self.pages)

    def get_page(self, page: int) -> PageChunk | None:
        for chunk in self.pages:
            if chunk.page == page:
                return chunk
        return None


@dataclass(frozen=True)
class Claim:
    claim_id: int
    statement: str
    doc_id: str
    page: int
    quote: str


@dataclass(frozen=True)
class CitationCheck:
    claim: Claim
    verified: bool
    status: str  # VERIFIED | MISSING_DOC | MISSING_PAGE | SHORT_QUOTE | WRONG_PAGE | PARAPHRASED | NOT_FOUND
    detail: str
    matched_page: int | None = None
    best_similarity: float = 0.0
    nearest_excerpt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim.claim_id,
            "statement": self.claim.statement,
            "doc_id": self.claim.doc_id,
            "page": self.claim.page,
            "quote": self.claim.quote,
            "verified": self.verified,
            "status": self.status,
            "detail": self.detail,
            "matched_page": self.matched_page,
            "best_similarity": round(self.best_similarity, 4),
            "nearest_excerpt": self.nearest_excerpt,
        }


@dataclass(frozen=True)
class VerificationResult:
    summary: str
    checks: tuple[CitationCheck, ...]
    total_claims: int
    verified_claims: int
    unverified_claims: int
    precision: float
    distinct_sources: int
    score: float
    passed: bool
    feedback: str
    parse_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "total_claims": self.total_claims,
            "verified_claims": self.verified_claims,
            "unverified_claims": self.unverified_claims,
            "precision": round(self.precision, 4),
            "distinct_sources": self.distinct_sources,
            "score": round(self.score, 4),
            "passed": self.passed,
            "parse_error": self.parse_error,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True)
class ChatResponse:
    content: str
    thinking: str
    done_reason: str
    prompt_eval_count: int
    eval_count: int
    wall_seconds: float
    error: str | None = None


@dataclass(frozen=True)
class AttemptRecord:
    attempt: int
    mode: str  # draft | repair | critic_repair | restart
    model: str
    critic_model: str | None
    temperature: float
    wall_seconds: float
    eval_count: int
    draft_hash: str
    duplicate: bool
    critic_used: bool
    critic_error: str | None
    critic_notes: str
    raw_content: str
    verification: VerificationResult
    is_new_best: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "mode": self.mode,
            "model": self.model,
            "critic_model": self.critic_model,
            "temperature": self.temperature,
            "wall_seconds": round(self.wall_seconds, 3),
            "eval_count": self.eval_count,
            "draft_hash": self.draft_hash,
            "duplicate": self.duplicate,
            "critic_used": self.critic_used,
            "critic_error": self.critic_error,
            "critic_notes": self.critic_notes,
            "raw_content": self.raw_content,
            "is_new_best": self.is_new_best,
            "verification": self.verification.to_dict(),
        }


@dataclass(frozen=True)
class ResearchConfig:
    model: str = "qwen3:4b-instruct-2507-q4_K_M"
    critic_model: str | None = "qwen3:8b"
    max_attempts: int = 6
    min_claims: int = 3
    top_k_chunks: int = 8
    temperature: float = 0.25
    repeat_penalty: float = 1.03
    num_ctx: int = 8192
    num_predict: int = 2048
    request_timeout: float = 300.0
    critic_timeout: float = 300.0
    cooldown_seconds: float = 1.5
    think: bool | None = None
    seed: int = 42
    strict_output: bool = True
    use_caffeinate: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
