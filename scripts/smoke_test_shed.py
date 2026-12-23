#!/usr/bin/env python3
"""shed job: Live Ollama end-to-end smoke test of cite-or-die using Exp 7 champion models (4b + 8b critic, ~3-8m)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cite_or_die.cli import main

if __name__ == "__main__":
    raise SystemExit(
        main([
            "research",
            "--docs", str(ROOT / "examples" / "sample_records"),
            "--query", "What abnormal lab results were found, what is the exact medication plan, and what were the cardiac findings?",
            "--model", "qwen3:4b-instruct-2507-q4_K_M",
            "--critic-model", "qwen3:8b",
            "--max-attempts", "5",
            "--min-claims", "4",
            "--temperature", "0.25",
            "--repeat-penalty", "1.03",
            "--out", str(ROOT / "runs" / "smoke_test_4b_8b"),
        ])
    )
