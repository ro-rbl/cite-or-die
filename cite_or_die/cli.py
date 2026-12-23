from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import run_research
from .ingest import load_corpus
from .models import ChatResponse, ResearchConfig
from .ollama_client import OllamaClient
from .report import write_all_reports
from .verifier import verify_draft


class _DemoScriptedClient:
    """Offline deterministic client showing hallucination rejection -> critic audit -> 100% verified pass."""

    def __init__(self) -> None:
        self.calls = 0

    def list_models(self) -> list[str]:
        return ["demo-drafter-4b", "demo-critic-8b"]

    def chat(self, model: str, messages: list[dict[str, str]], **kwargs) -> ChatResponse:
        self.calls += 1
        sys_prompt = messages[0]["content"] if messages else ""
        if "skeptical forensic citation auditor" in sys_prompt:
            return ChatResponse(
                content=(
                    "- KEEP Claim #1 (verified on lab_panel_2026#p1).\n"
                    "- FIX Claim #2: wrong page! Move to lab_panel_2026#p2 and keep exact quote.\n"
                    '- FIX Claim #3: paraphrased! Copy verbatim from consult_notes_2026#p1: '
                    '"Continue levothyroxine 50 mcg daily and recheck TSH and free T4 in 8 weeks."\n'
                    '- ADD Claim #4 from consult_notes_2026#p2: '
                    '"No adverse cardiac symptoms reported; resting heart rate measured at 68 bpm."'
                ),
                thinking="",
                done_reason="stop",
                prompt_eval_count=620,
                eval_count=120,
                wall_seconds=1.1,
            )

        if self.calls == 1:
            # Round 1: 1 valid claim, 1 wrong-page claim, 1 hallucinated/paraphrased claim
            payload = {
                "summary": "Lab results show elevated TSH and low vitamin D with a planned medication follow-up.",
                "claims": [
                    {
                        "statement": "TSH was elevated above the reference range on March 14, 2026.",
                        "doc_id": "lab_panel_2026",
                        "page": 1,
                        "quote": "TSH (Thyroid Stimulating Hormone): 6.84 mIU/L (Ref: 0.45 - 4.50 mIU/L) [HIGH]",
                    },
                    {
                        "statement": "Vitamin D 25-OH was deficient at 19 ng/mL.",
                        "doc_id": "lab_panel_2026",
                        "page": 1,  # intentional wrong page (actually on page 2!)
                        "quote": "Vitamin D, 25-Hydroxy: 19 ng/mL (Ref: 30 - 100 ng/mL) [LOW]",
                    },
                    {
                        "statement": "The doctor increased levothyroxine to 100 mcg immediately.",
                        "doc_id": "consult_notes_2026",
                        "page": 1,
                        "quote": "Increase levothyroxine dose immediately to 100 mcg every morning.",  # hallucinated!
                    },
                ],
            }
            return ChatResponse(json.dumps(payload, indent=2), "", "stop", 700, 180, 1.4)

        if self.calls == 2:
            # Round 2 (fast repair): fixes wrong page, still paraphrases claim #3
            payload = {
                "summary": "Labs confirmed elevated TSH and low Vitamin D; endocrinology advised continuing current dose.",
                "claims": [
                    {
                        "statement": "TSH was elevated above the reference range on March 14, 2026.",
                        "doc_id": "lab_panel_2026",
                        "page": 1,
                        "quote": "TSH (Thyroid Stimulating Hormone): 6.84 mIU/L (Ref: 0.45 - 4.50 mIU/L) [HIGH]",
                    },
                    {
                        "statement": "Vitamin D 25-OH was low at 19 ng/mL.",
                        "doc_id": "lab_panel_2026",
                        "page": 2,
                        "quote": "Vitamin D, 25-Hydroxy: 19 ng/mL (Ref: 30 - 100 ng/mL) [LOW]",
                    },
                    {
                        "statement": "Patient should stay on 50 mcg levothyroxine and retest thyroid labs in two months.",
                        "doc_id": "consult_notes_2026",
                        "page": 1,
                        "quote": "Keep taking levothyroxine 50 mcg daily and recheck thyroid panel in 8 weeks.",  # paraphrased!
                    },
                ],
            }
            return ChatResponse(json.dumps(payload, indent=2), "", "stop", 820, 195, 1.6)

        # Round 3 (post-critic repair): 4/4 deterministically verified verbatim quotes!
        payload = {
            "summary": (
                "March 2026 labs show elevated TSH (6.84 mIU/L) and low 25-OH Vitamin D (19 ng/mL). "
                "Endocrinology recommended continuing levothyroxine 50 mcg daily with an 8-week lab recheck "
                "and noted no adverse cardiac symptoms."
            ),
            "claims": [
                {
                    "statement": "TSH was elevated at 6.84 mIU/L against a 0.45-4.50 mIU/L reference range.",
                    "doc_id": "lab_panel_2026",
                    "page": 1,
                    "quote": "TSH (Thyroid Stimulating Hormone): 6.84 mIU/L (Ref: 0.45 - 4.50 mIU/L) [HIGH]",
                },
                {
                    "statement": "Vitamin D 25-Hydroxy was low at 19 ng/mL.",
                    "doc_id": "lab_panel_2026",
                    "page": 2,
                    "quote": "Vitamin D, 25-Hydroxy: 19 ng/mL (Ref: 30 - 100 ng/mL) [LOW]",
                },
                {
                    "statement": "Endocrinology advised staying on levothyroxine 50 mcg daily and rechecking TSH and free T4 in 8 weeks.",
                    "doc_id": "consult_notes_2026",
                    "page": 1,
                    "quote": "Continue levothyroxine 50 mcg daily and recheck TSH and free T4 in 8 weeks.",
                },
                {
                    "statement": "No adverse cardiac symptoms were reported and resting heart rate was 68 bpm.",
                    "doc_id": "consult_notes_2026",
                    "page": 2,
                    "quote": "No adverse cardiac symptoms reported; resting heart rate measured at 68 bpm.",
                },
            ],
        }
        return ChatResponse(json.dumps(payload, indent=2), "", "stop", 950, 240, 1.9)


def cmd_inspect(args: argparse.Namespace) -> int:
    docs = load_corpus([Path(p) for p in args.paths])
    print(f"Loaded {len(docs)} document(s), {sum(d.page_count for d in docs)} page(s):")
    for d in docs:
        total_chars = sum(p.char_count for p in d.pages)
        note = " [SCANNED/IMAGE-ONLY: 0 extractable text chars — OCR required]" if d.file_type == "pdf" and total_chars == 0 else ""
        print(f"  - {d.doc_id} ({d.file_type}, {d.page_count} page(s), {total_chars:,} chars){note} -> {d.source_path}")
        if args.snippets:
            for p in d.pages:
                preview = p.text.replace("\n", " ")[:110]
                print(f"      [p{p.page}] {preview}...")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    docs = load_corpus([Path(p) for p in args.docs])
    raw = Path(args.draft).read_text(encoding="utf-8")
    res = verify_draft(raw, docs, min_claims=args.min_claims)
    print(res.feedback)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    return 0 if res.passed else 2


def cmd_demo(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    sample_dir = repo_root / "examples" / "sample_records"
    out_dir = Path(args.out).resolve()
    docs = load_corpus([sample_dir])
    query = "Summarize abnormal lab markers, medication plan, and cardiac status with exact citations."
    cfg = ResearchConfig(
        model="demo-drafter-4b",
        critic_model="demo-critic-8b",
        max_attempts=4,
        min_claims=3,
        cooldown_seconds=0.0,
        use_caffeinate=False,
    )
    attempts, best, _ = run_research(
        client=_DemoScriptedClient(),
        docs=docs,
        query=query,
        out_dir=out_dir,
        config=cfg,
    )
    artifacts = write_all_reports(query=query, attempts=attempts, best=best, docs=docs, config=cfg, out_dir=out_dir)
    print(artifacts["terminal_summary"])
    print(
        f"\nWrote:\n  {artifacts['dossier_md']}\n  {artifacts['dossier_html']}\n  {artifacts['chart_svg']}"
    )
    return 0 if best.verification.passed else 1


def cmd_research(args: argparse.Namespace) -> int:
    docs = load_corpus([Path(p) for p in args.docs])
    client = OllamaClient(host=args.host)
    try:
        installed = set(client.list_models())
    except Exception as exc:
        print(f"ERROR: Could not reach Ollama at {client.host}: {exc}", file=sys.stderr)
        return 1

    needed = {args.model}
    if args.critic_model:
        needed.add(args.critic_model)
    missing = sorted(m for m in needed if m not in installed)
    if missing:
        print(f"ERROR: Missing Ollama model(s): {', '.join(missing)}", file=sys.stderr)
        print("Installed models:", ", ".join(sorted(installed)), file=sys.stderr)
        return 1

    cfg = ResearchConfig(
        model=args.model,
        critic_model=args.critic_model if args.critic_model != "none" else None,
        max_attempts=args.max_attempts,
        min_claims=args.min_claims,
        top_k_chunks=args.top_k,
        temperature=args.temperature,
        repeat_penalty=args.repeat_penalty,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        request_timeout=args.timeout,
        critic_timeout=args.critic_timeout,
        cooldown_seconds=args.cooldown,
        think=False if args.no_think else (True if args.think else None),
        seed=args.seed,
        use_caffeinate=not args.no_caffeinate,
    )
    out_dir = Path(args.out).resolve()
    attempts, best, _ = run_research(
        client=client,
        docs=docs,
        query=args.query,
        out_dir=out_dir,
        config=cfg,
    )
    artifacts = write_all_reports(
        query=args.query,
        attempts=attempts,
        best=best,
        docs=docs,
        config=cfg,
        out_dir=out_dir,
    )
    print(artifacts["terminal_summary"])
    print(
        f"\nWrote:\n  {artifacts['dossier_md']}\n  {artifacts['dossier_html']}\n  {artifacts['chart_svg']}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="cite-or-die",
        description="100% local private PDF/records deep-researcher with deterministic quote verification.",
    )
    p.add_argument("--host", default=None, help="Ollama URL (default: $OLLAMA_HOST or http://127.0.0.1:11434)")
    sub = p.add_subparsers(dest="command", required=True)

    sp_demo = sub.add_parser("demo", help="Run an offline deterministic 3-round demo on bundled sample records.")
    sp_demo.add_argument("--out", default="examples/demo_out", help="Directory for demo dossier & SVG chart.")
    sp_demo.set_defaults(func=cmd_demo)

    sp_ins = sub.add_parser("inspect", help="Ingest local PDF/Markdown/text files and inspect extracted pages.")
    sp_ins.add_argument("paths", nargs="+", help="Files or directories to inspect.")
    sp_ins.add_argument("--snippets", action="store_true", help="Print first 110 chars of each extracted page.")
    sp_ins.set_defaults(func=cmd_inspect)

    sp_ver = sub.add_parser("verify", help="Deterministically verify a JSON or Markdown draft against local docs.")
    sp_ver.add_argument("--docs", nargs="+", required=True, help="Source files or directories.")
    sp_ver.add_argument("--draft", required=True, help="Path to draft JSON or Markdown file.")
    sp_ver.add_argument("--min-claims", type=int, default=3)
    sp_ver.add_argument("--json", action="store_true", help="Also emit machine-readable verification JSON.")
    sp_ver.set_defaults(func=cmd_verify)

    sp_res = sub.add_parser("research", help="Run the local Ollama best-draft + critic + quote-verifier loop.")
    sp_res.add_argument("--docs", nargs="+", required=True, help="Source files or directories (.pdf, .md, .txt, .csv).")
    sp_res.add_argument("--query", required=True, help="Research question to investigate.")
    sp_res.add_argument("--out", default="runs/latest", help="Output directory for dossier, SVG, and attempts.jsonl.")
    sp_res.add_argument("--model", default="qwen3:4b-instruct-2507-q4_K_M", help="Drafter Ollama model.")
    sp_res.add_argument("--critic-model", default="qwen3:8b", help="Skeptical critic Ollama model (or 'none').")
    sp_res.add_argument("--max-attempts", type=int, default=6)
    sp_res.add_argument("--min-claims", type=int, default=3)
    sp_res.add_argument("--top-k", type=int, default=8, help="Max retrieved pages to pass in context.")
    sp_res.add_argument("--temperature", type=float, default=0.25)
    sp_res.add_argument("--repeat-penalty", type=float, default=1.03)
    sp_res.add_argument("--num-ctx", type=int, default=8192)
    sp_res.add_argument("--num-predict", type=int, default=2048)
    sp_res.add_argument("--timeout", type=float, default=300.0)
    sp_res.add_argument("--critic-timeout", type=float, default=300.0)
    sp_res.add_argument("--cooldown", type=float, default=1.5)
    sp_res.add_argument("--think", action="store_true")
    sp_res.add_argument("--no-think", action="store_true")
    sp_res.add_argument("--seed", type=int, default=42)
    sp_res.add_argument("--no-caffeinate", action="store_true")
    sp_res.set_defaults(func=cmd_research)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
