#!/usr/bin/env python3
"""shed job: Exp 17 — cite-or-die multi-page compressed PDF + clinical records eval across 3 model combos (~30-40m)."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cite_or_die.engine import run_research
from cite_or_die.ingest import load_corpus, write_minimal_pdf
from cite_or_die.models import ResearchConfig
from cite_or_die.ollama_client import OllamaClient
from cite_or_die.report import write_all_reports

CONTRACT_PDF_PAGES = [
    (
        "MASTER SAAS SUBSCRIPTION AGREEMENT (SYNTHETIC EVAL)\n"
        "Agreement ID: MSA-2026-8841 | Effective Date: 2026-01-15\n"
        "Vendor: Northstar Cloud Systems LLC | Customer: Meridian BioLabs Inc.\n\n"
        "SECTION 1. FEES AND BILLING\n"
        "1.1 Annual Base Subscription Fee: $48,000 USD payable annually net-30 from invoice date.\n"
        "1.2 Overage Rate: API usage exceeding 2,000,000 calls per quarter is billed at $12.50 per 10,000 calls.\n"
        "1.3 Late Payment Interest: Undisputed overdue amounts accrue interest at 1.5% per month."
    ),
    (
        "SECTION 2. TERM, AUTO-RENEWAL, AND TERMINATION\n"
        "2.1 Initial Term: Twenty-four (24) months beginning on 2026-01-15 and ending 2028-01-14.\n"
        "2.2 Auto-Renewal Cap: Agreement automatically renews for successive 12-month terms unless either party "
        "gives written notice of non-renewal at least 60 days prior to the end of the then-current term.\n"
        "2.3 Renewal Price Escalator: Annual renewal fee increases shall not exceed 4% above the prior year fee."
    ),
    (
        "SECTION 3. SERVICE LEVEL AGREEMENT AND DATA PRIVACY\n"
        "3.1 Uptime Commitment: Vendor guarantees 99.95% monthly uptime excluding scheduled Sunday maintenance.\n"
        "3.2 Service Credits: Monthly uptime below 99.90% entitles Customer to a 10% credit on monthly prorated fees.\n"
        "3.3 Data Deletion: Upon termination, Vendor must permanently purge all Customer Data within 30 calendar days "
        "and provide written deletion certification."
    ),
    (
        "SECTION 4. LIABILITY CAP AND CARVE-OUTS\n"
        "4.1 General Liability Cap: Aggregate liability of either party shall not exceed the total fees paid by "
        "Customer in the twelve (12) months preceding the claim.\n"
        "4.2 Super-Cap for Data Breach: Confidentiality breaches and unauthorized data disclosure are subject to "
        "an enhanced cap equal to 2x annual fees ($96,000 USD).\n"
        "4.3 Governing Law: This Agreement is governed by the laws of the State of Delaware."
    ),
]

SCENARIOS = [
    (
        "clinical_records",
        "What abnormal lab results were found, what is the exact medication plan, and what were the cardiac findings?",
        4,
    ),
    (
        "saas_contract_pdf",
        "Summarize the annual fee, auto-renewal notice window, uptime SLA, data deletion timeline, and data breach liability cap with exact quotes.",
        4,
    ),
]

CONFIGS = [
    ("4b_plus_8b_critic", "qwen3:4b-instruct-2507-q4_K_M", "qwen3:8b", None),
    ("4b_plus_gemma4_critic", "qwen3:4b-instruct-2507-q4_K_M", "gemma4:12b", None),
    ("gemma4_solo", "gemma4:12b", "gemma4:12b", False),
]


if __name__ == "__main__":
    out_root = ROOT / "runs" / "overnight_eval"
    out_root.mkdir(parents=True, exist_ok=True)

    # Create real multi-page FlateDecode PDF fixture for evaluation
    pdf_dir = out_root / "fixtures_pdf"
    pdf_path = write_minimal_pdf(pdf_dir / "northstar_msa_2026.pdf", CONTRACT_PDF_PAGES, compress=True)
    print(f"[exp17] Generated compressed 4-page PDF fixture: {pdf_path}", flush=True)

    client = OllamaClient()
    installed = set(client.list_models())
    print(f"[exp17] Installed models checked ({len(installed)} available).", flush=True)

    t0 = time.monotonic()
    rows: list[dict] = []

    for scenario_name, query, min_claims in SCENARIOS:
        doc_path = ROOT / "examples" / "sample_records" if scenario_name == "clinical_records" else pdf_dir
        docs = load_corpus([doc_path])
        for cfg_name, drafter, critic, think_flag in CONFIGS:
            if time.monotonic() - t0 > 38 * 60:
                print("[exp17] Budget cap (38m) reached; stopping.", flush=True)
                break
            if drafter not in installed or critic not in installed:
                print(f"[exp17] Skipping {cfg_name}: missing model ({drafter} / {critic})", flush=True)
                continue
            run_dir = out_root / f"{scenario_name}__{cfg_name}"
            cfg = ResearchConfig(
                model=drafter,
                critic_model=critic,
                max_attempts=5,
                min_claims=min_claims,
                temperature=0.25,
                repeat_penalty=1.03,
                think=think_flag,
                request_timeout=300.0,
                critic_timeout=300.0,
                cooldown_seconds=1.5,
            )
            print(f"\n=== Running {scenario_name} | {cfg_name} ({drafter} + {critic}) ===", flush=True)
            attempts, best, _ = run_research(
                client=client,
                docs=docs,
                query=query,
                out_dir=run_dir,
                config=cfg,
            )
            write_all_reports(
                query=query,
                attempts=attempts,
                best=best,
                docs=docs,
                config=cfg,
                out_dir=run_dir,
            )
            v = best.verification
            row = {
                "scenario": scenario_name,
                "config": cfg_name,
                "drafter": drafter,
                "critic": critic,
                "passed": v.passed,
                "verified": v.verified_claims,
                "total": v.total_claims,
                "precision_pct": round(v.precision * 100.0, 1),
                "score": round(v.score, 3),
                "attempts": len(attempts),
                "best_try": best.attempt,
                "critic_calls": sum(1 for a in attempts if a.critic_used),
                "wall_s": round(sum(a.wall_seconds for a in attempts), 1),
            }
            rows.append(row)
            print(
                f"  -> passed={row['passed']} verified={row['verified']}/{row['total']} "
                f"({row['precision_pct']}%) score={row['score']} tries={row['attempts']} wall={row['wall_s']}s",
                flush=True,
            )

    (out_root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    md_lines = [
        "# cite-or-die Overnight Multi-Model & PDF Evaluation",
        "",
        "| Scenario | Config | Pass | Verified | Precision | Score | Tries | Critic Calls | Wall (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['scenario']}` | `{r['config']}` | {'PASS' if r['passed'] else 'PARTIAL'} | "
            f"{r['verified']}/{r['total']} | {r['precision_pct']}% | {r['score']} | "
            f"{r['attempts']} | {r['critic_calls']} | {r['wall_s']} |"
        )
    summary_md = "\n".join(md_lines) + "\n"
    (out_root / "summary.md").write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md, flush=True)
