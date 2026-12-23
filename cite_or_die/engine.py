from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .models import AttemptRecord, Document, PageChunk, ResearchConfig
from .ollama_client import ChatClient
from .retriever import format_evidence_context, retrieve_top_chunks
from .verifier import verify_draft

SYSTEM_DRAFTER = (
    "You are a forensic research analyst operating under a strict CITE-OR-DIE rule.\n"
    "Every single factual claim MUST include an EXACT, character-for-character verbatim quote copied directly "
    "from the provided SOURCE blocks, along with the exact doc_id and integer page number.\n"
    "NEVER paraphrase a quote. NEVER invent numbers, dates, or page numbers.\n"
    "Return ONLY valid JSON matching this exact schema:\n"
    "{\n"
    '  "summary": "2-3 sentence synthesis supported strictly by your claims",\n'
    '  "claims": [\n'
    "    {\n"
    '      "statement": "Clear factual finding answering the user query",\n'
    '      "doc_id": "exact_doc_id_from_SOURCE_header",\n'
    '      "page": 1,\n'
    '      "quote": "exact verbatim substring (>= 15 chars) copied from that page"\n'
    "    }\n"
    "  ]\n"
    "}"
)

SYSTEM_CRITIC = (
    "You are a skeptical forensic citation auditor.\n"
    "Compare the candidate JSON draft against the raw SOURCE blocks and the deterministic verifier failures.\n"
    "In <= 8 crisp bullets, tell the drafter:\n"
    "1. Which verified claims to KEEP untouched.\n"
    "2. For each REJECTED claim, copy the EXACT verbatim substring from the SOURCE block (with exact doc_id and page) "
    "that fixes it — or instruct to DELETE the claim if unsupported.\n"
    "3. Any critical fact in the SOURCE blocks answering the query that the draft missed.\n"
    "Do NOT write JSON yourself; give exact, surgical repair instructions."
)


@contextmanager
def _exclusive_out_lock(out_dir: Path) -> Iterator[None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".lock"
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        fh.close()
        raise RuntimeError(f"Output directory {out_dir} is already locked by another cite-or-die run.") from exc
    try:
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()}\n")
        fh.flush()
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


@contextmanager
def _macos_caffeinate(enabled: bool) -> Iterator[None]:
    proc: subprocess.Popen[bytes] | None = None
    if enabled and platform.system() == "Darwin":
        try:
            proc = subprocess.Popen(
                ["caffeinate", "-i", "-w", str(os.getpid())],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            proc = None
    try:
        yield
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _build_initial_messages(query: str, evidence_text: str, min_claims: int) -> list[dict[str, str]]:
    user_prompt = (
        f"RESEARCH QUERY:\n{query}\n\n"
        f"REQUIREMENTS:\n"
        f"- Provide at least {min_claims} distinct, high-signal factual claims answering the query.\n"
        f"- Every claim's `quote` MUST be an EXACT verbatim substring from its cited `[doc_id#pN]` SOURCE block.\n"
        f"- Output ONLY valid JSON.\n\n"
        f"SOURCES:\n{evidence_text}"
    )
    return [
        {"role": "system", "content": SYSTEM_DRAFTER},
        {"role": "user", "content": user_prompt},
    ]


def _build_repair_messages(
    query: str,
    evidence_text: str,
    best_record: AttemptRecord,
    critic_notes: str,
    min_claims: int,
    fresh_restart: bool,
) -> list[dict[str, str]]:
    if fresh_restart:
        user_prompt = (
            f"RESEARCH QUERY:\n{query}\n\n"
            f"Previous drafts got stuck repeating the same unverified citations.\n"
            f"Start cleanly from the SOURCE blocks below and produce at least {min_claims} claims where EVERY `quote` "
            f"is copied verbatim character-for-character from the cited `[doc_id#pN]` block.\n\n"
            f"VERIFIER DIAGNOSTICS FROM BEST DRAFT:\n{best_record.verification.feedback}\n\n"
            f"SOURCES:\n{evidence_text}"
        )
    else:
        critic_section = f"\nSKEPTICAL CRITIC AUDIT:\n{critic_notes}\n" if critic_notes else ""
        user_prompt = (
            f"RESEARCH QUERY:\n{query}\n\n"
            f"BEST DRAFT SO FAR (score={best_record.verification.score:.3f}, "
            f"verified={best_record.verification.verified_claims}/{best_record.verification.total_claims}):\n"
            f"{best_record.raw_content}\n\n"
            f"DETERMINISTIC VERIFIER FEEDBACK:\n{best_record.verification.feedback}\n"
            f"{critic_section}\n"
            f"TASK:\n"
            f"- KEEP all already-VERIFIED claims intact.\n"
            f"- FIX every REJECTED claim by copying the exact verbatim substring and page number from SOURCES, "
            f"or remove any unsupported claim.\n"
            f"- Ensure at least {min_claims} verified claims with 0 rejected claims.\n"
            f"- Output ONLY valid JSON.\n\n"
            f"SOURCES:\n{evidence_text}"
        )
    return [
        {"role": "system", "content": SYSTEM_DRAFTER},
        {"role": "user", "content": user_prompt},
    ]


def _build_critic_messages(query: str, evidence_text: str, best_record: AttemptRecord) -> list[dict[str, str]]:
    user_prompt = (
        f"RESEARCH QUERY:\n{query}\n\n"
        f"CURRENT BEST DRAFT:\n{best_record.raw_content}\n\n"
        f"DETERMINISTIC VERIFIER FEEDBACK:\n{best_record.verification.feedback}\n\n"
        f"RAW SOURCES:\n{evidence_text}"
    )
    return [
        {"role": "system", "content": SYSTEM_CRITIC},
        {"role": "user", "content": user_prompt},
    ]


def run_research(
    *,
    client: ChatClient,
    docs: list[Document],
    query: str,
    out_dir: Path,
    config: ResearchConfig,
    preselected_chunks: list[PageChunk] | None = None,
) -> tuple[list[AttemptRecord], AttemptRecord, list[PageChunk]]:
    """Run the Exp-7 winning best-draft + skeptical critic + deterministic quote-verifier loop."""
    if not docs:
        raise ValueError("No documents loaded.")

    chunks = (
        preselected_chunks
        if preselected_chunks is not None
        else retrieve_top_chunks(docs, query, top_k=config.top_k_chunks)
    )
    if not chunks:
        raise ValueError("Loaded documents contain no extractable text.")
    evidence_text = format_evidence_context(chunks)

    attempts: list[AttemptRecord] = []
    best: AttemptRecord | None = None
    seen_hashes: set[str] = set()
    dup_streak = 0

    with _exclusive_out_lock(out_dir), _macos_caffeinate(config.use_caffeinate):
        meta_path = out_dir / "meta.json"
        attempts_path = out_dir / "attempts.jsonl"
        if attempts_path.exists():
            attempts_path.unlink()
        meta_path.write_text(
            json.dumps(
                {
                    "query": query,
                    "docs": [{"doc_id": d.doc_id, "pages": d.page_count, "type": d.file_type} for d in docs],
                    "retrieved_chunks": [f"{c.doc_id}#p{c.page}" for c in chunks],
                    "config": config.to_dict(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        for attempt in range(1, config.max_attempts + 1):
            critic_used = False
            critic_error: str | None = None
            critic_notes = ""
            fresh_restart = False

            if attempt == 1 or best is None:
                mode = "draft"
                temp = config.temperature
                messages = _build_initial_messages(query, evidence_text, config.min_claims)
            else:
                # Exp 7 winning rule: NEVER blindly discard best draft; only restart on dup_streak >= 2
                if dup_streak >= 2:
                    mode = "restart"
                    fresh_restart = True
                    temp = min(0.65, config.temperature + 0.30)
                    dup_streak = 0
                elif attempt >= 3:
                    mode = "critic_repair"
                    temp = min(0.55, config.temperature + 0.15)
                    critic_model = config.critic_model or config.model
                    critic_used = True
                    c_resp = client.chat(
                        critic_model,
                        _build_critic_messages(query, evidence_text, best),
                        temperature=0.15,
                        seed=config.seed + attempt * 100,
                        num_ctx=config.num_ctx,
                        num_predict=768,
                        think=config.think,
                        repeat_penalty=config.repeat_penalty,
                        timeout_seconds=config.critic_timeout,
                    )
                    if c_resp.error or not c_resp.content.strip():
                        critic_error = c_resp.error or "Empty critic response"
                    else:
                        critic_notes = c_resp.content.strip()
                else:
                    mode = "repair"
                    temp = min(0.45, config.temperature + 0.10)

                messages = _build_repair_messages(
                    query=query,
                    evidence_text=evidence_text,
                    best_record=best,
                    critic_notes=critic_notes,
                    min_claims=config.min_claims,
                    fresh_restart=fresh_restart,
                )

            resp = client.chat(
                config.model,
                messages,
                temperature=temp,
                seed=config.seed + attempt,
                num_ctx=config.num_ctx,
                num_predict=config.num_predict,
                think=config.think,
                repeat_penalty=config.repeat_penalty,
                timeout_seconds=config.request_timeout,
            )

            raw_content = resp.content if not resp.error else ""
            draft_hash = _hash_text(raw_content)
            is_dup = draft_hash in seen_hashes and bool(raw_content.strip())
            seen_hashes.add(draft_hash)
            dup_streak = dup_streak + 1 if is_dup else 0

            if resp.error:
                v_res = verify_draft("", docs, min_claims=config.min_claims)
                v_res = v_res.__class__(
                    summary="",
                    checks=(),
                    total_claims=0,
                    verified_claims=0,
                    unverified_claims=0,
                    precision=0.0,
                    distinct_sources=0,
                    score=0.0,
                    passed=False,
                    feedback=f"MODEL ERROR: {resp.error}",
                    parse_error=resp.error,
                )
            else:
                v_res = verify_draft(raw_content, docs, min_claims=config.min_claims)

            is_new_best = (
                best is None
                or (v_res.passed and not best.verification.passed)
                or (
                    v_res.passed == best.verification.passed
                    and (v_res.score, v_res.verified_claims, -v_res.unverified_claims)
                    > (best.verification.score, best.verification.verified_claims, -best.verification.unverified_claims)
                )
            )

            record = AttemptRecord(
                attempt=attempt,
                mode=mode,
                model=config.model,
                critic_model=(config.critic_model or config.model) if critic_used else None,
                temperature=temp,
                wall_seconds=resp.wall_seconds,
                eval_count=resp.eval_count,
                draft_hash=draft_hash,
                duplicate=is_dup,
                critic_used=critic_used,
                critic_error=critic_error,
                critic_notes=critic_notes,
                raw_content=raw_content,
                verification=v_res,
                is_new_best=is_new_best,
            )
            attempts.append(record)
            _append_jsonl(attempts_path, record.to_dict())
            if is_new_best:
                best = record

            if v_res.passed:
                break
            if attempt < config.max_attempts and config.cooldown_seconds > 0:
                time.sleep(config.cooldown_seconds)

    assert best is not None
    return attempts, best, chunks
