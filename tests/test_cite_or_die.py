from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

from cite_or_die.cli import main
from cite_or_die.engine import run_research
from cite_or_die.ingest import (
    _extract_text_from_pdf_stream,
    _parse_tounicode_cmap,
    _text_readability_score,
    load_corpus,
    load_document,
    write_minimal_pdf,
)
from cite_or_die.models import ChatResponse, ResearchConfig
from cite_or_die.report import write_all_reports
from cite_or_die.retriever import retrieve_top_chunks
from cite_or_die.verifier import parse_draft, verify_draft

REPO_ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = REPO_ROOT / ".work_tests"


class _FakeClient:
    def __init__(self, drafter_responses: list[str], critic_responses: list[str] | None = None) -> None:
        self.drafter_responses = list(drafter_responses)
        self.critic_responses = list(critic_responses or [])
        self.drafter_calls = 0
        self.critic_calls = 0
        self.seen_models: list[str] = []

    def list_models(self) -> list[str]:
        return ["m-draft", "m-critic"]

    def chat(self, model: str, messages: list[dict[str, str]], **kwargs) -> ChatResponse:
        self.seen_models.append(model)
        sys_msg = messages[0]["content"] if messages else ""
        if "skeptical forensic citation auditor" in sys_msg:
            self.critic_calls += 1
            text = self.critic_responses.pop(0) if self.critic_responses else "Keep valid claims, fix quotes."
            return ChatResponse(text, "", "stop", 100, 40, 0.2)
        self.drafter_calls += 1
        text = self.drafter_responses.pop(0) if self.drafter_responses else "{}"
        return ChatResponse(text, "", "stop", 200, 80, 0.3)


class TestIngestAndRetrieval(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = WORK_ROOT / self._testMethodName
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.tmp.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pure_python_pdf_compressed_and_uncompressed(self) -> None:
        p1 = "Contract Section 1: Annual fee is $12,400 due on January 15, 2026."
        p2 = "Contract Section 2: Termination requires 60 days written notice (certified mail)."
        pdf_comp = write_minimal_pdf(self.tmp / "lease_comp.pdf", [p1, p2], compress=True)
        pdf_raw = write_minimal_pdf(self.tmp / "lease_raw.pdf", [p1, p2], compress=False)

        for path in (pdf_comp, pdf_raw):
            doc = load_document(path)
            self.assertEqual(doc.file_type, "pdf")
            self.assertEqual(doc.page_count, 2)
            self.assertIn("Annual fee is $12,400", doc.pages[0].text)
            self.assertIn("60 days written notice", doc.pages[1].text)

    def test_tounicode_cmap_and_horizontal_td_kerning(self) -> None:
        cmap_src = b"""
        1 begincodespacerange <0000> <FFFF> endcodespacerange
        3 beginbfchar
        <0003> <0020>
        <002C> <0049>
        <0036> <0053>
        endbfchar
        1 beginbfrange
        <0044> <0046> <0061>
        endbfrange
        """
        cmap = _parse_tounicode_cmap(cmap_src)
        # Simulate Google Docs horizontal "dx 0 Td" between glyphs and vertical "0 -14 Td" between lines
        stream = b"BT /F4 12 Tf 72 720 Td <0036> Tj 8 0 Td <0044> Tj 6 0 Td <0046> Tj 0 -14 Td <002C00030045> Tj ET"
        extracted = _extract_text_from_pdf_stream(stream, {b"/F4": cmap})
        self.assertEqual(extracted, "Sac\nI b")

        # Readability scorer must strongly prefer decoded English over CID-shifted gibberish
        gibberish = ["4 X H V W L R Q V   W R   5 H V S R Q G"]
        english = ["Questions to Respond To: There are many reasons given in the article."]
        self.assertGreater(_text_readability_score(english), _text_readability_score(gibberish) * 10)

    def test_load_corpus_and_bm25_retrieval(self) -> None:
        (self.tmp / "alpha.txt").write_text(
            "Quarterly revenue hit $4.2M.\n--- PAGE 2 ---\nServer uptime was 99.98% across 2026.",
            encoding="utf-8",
        )
        (self.tmp / "beta.md").write_text(
            "Coffee machine maintenance happens every Friday afternoon.",
            encoding="utf-8",
        )
        docs = load_corpus([self.tmp])
        self.assertEqual(len(docs), 2)
        chunks = retrieve_top_chunks(docs, "What was the 2026 server uptime percentage?", top_k=1)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].doc_id, "alpha")
        self.assertEqual(chunks[0].page, 2)


class TestDeterministicVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.docs = load_corpus([REPO_ROOT / "examples" / "sample_records"])

    def test_exact_wrong_page_paraphrase_short_and_hallucinated(self) -> None:
        draft = json.dumps({
            "summary": "Mixed test",
            "claims": [
                {
                    "statement": "TSH was 6.84 mIU/L.",
                    "doc_id": "lab_panel_2026",
                    "page": 1,
                    "quote": "TSH (Thyroid Stimulating Hormone): 6.84 mIU/L (Ref: 0.45 - 4.50 mIU/L) [HIGH]",
                },
                {
                    "statement": "Vitamin D was low.",
                    "doc_id": "lab_panel_2026",
                    "page": 1,  # wrong page! actually page 2
                    "quote": "Vitamin D, 25-Hydroxy: 19 ng/mL (Ref: 30 - 100 ng/mL) [LOW]",
                },
                {
                    "statement": "Stay on levothyroxine.",
                    "doc_id": "consult_notes_2026",
                    "page": 1,
                    "quote": "Continue levothyroxine 50 mcg every day and retest TSH and free T4 in 8 weeks.",
                },
                {
                    "statement": "Short quote attempt.",
                    "doc_id": "consult_notes_2026",
                    "page": 1,
                    "quote": "50 mcg",
                },
                {
                    "statement": "Completely invented MRI finding.",
                    "doc_id": "consult_notes_2026",
                    "page": 2,
                    "quote": "Brain MRI revealed completely normal pituitary gland volume.",
                },
                {
                    "statement": "Bad doc id.",
                    "doc_id": "nonexistent_doc",
                    "page": 1,
                    "quote": "Some long quote that does not belong to any file.",
                },
            ],
        })
        res = verify_draft(draft, self.docs, min_claims=2)
        self.assertFalse(res.passed)
        self.assertEqual(res.verified_claims, 1)
        self.assertEqual(res.unverified_claims, 5)
        statuses = [c.status for c in res.checks]
        self.assertEqual(
            statuses,
            ["VERIFIED", "WRONG_PAGE", "PARAPHRASED", "SHORT_QUOTE", "NOT_FOUND", "MISSING_DOC"],
        )
        self.assertEqual(res.checks[1].matched_page, 2)

    def test_inline_markdown_cite_format_parser(self) -> None:
        md = (
            "Summary: Lab panel highlights.\n"
            '- TSH was high [CITE: lab_panel_2026#p1 | "TSH (Thyroid Stimulating Hormone): 6.84 mIU/L (Ref: 0.45 - 4.50 mIU/L) [HIGH]"]\n'
            '- Resting HR was 68 bpm [CITE: consult_notes_2026#p2 | "No adverse cardiac symptoms reported; resting heart rate measured at 68 bpm."]\n'
        )
        summary, claims, err = parse_draft(md)
        self.assertIsNone(err)
        self.assertEqual(len(claims), 2)
        self.assertIn("Lab panel", summary)
        res = verify_draft(md, self.docs, min_claims=2)
        self.assertTrue(res.passed)
        self.assertEqual(res.precision, 1.0)

    def test_doc_id_with_embedded_page_suffix_is_normalized(self) -> None:
        draft = json.dumps({
            "summary": "Small-model doc_id#pN format normalization",
            "claims": [
                {
                    "statement": "Low Vitamin D on page 2.",
                    "doc_id": "lab_panel_2026#p2",
                    "page": 1,
                    "quote": "Vitamin D, 25-Hydroxy: 19 ng/mL (Ref: 30 - 100 ng/mL) [LOW]",
                },
                {
                    "statement": "Resting HR 68 bpm on page 2.",
                    "doc_id": "consult_notes_2026#p2",
                    "page": 1,
                    "quote": "No adverse cardiac symptoms reported; resting heart rate measured at 68 bpm.",
                },
            ],
        })
        res = verify_draft(draft, self.docs, min_claims=2)
        self.assertTrue(res.passed)
        self.assertEqual([c.claim.doc_id for c in res.checks], ["lab_panel_2026", "consult_notes_2026"])
        self.assertEqual([c.claim.page for c in res.checks], [2, 2])

    def test_inner_quote_style_and_pdf_punctuation_spacing_normalized(self) -> None:
        from cite_or_die.models import Document, PageChunk

        page_text = (
            '“It was an accretion, a tipping point, ” Mr. Haass, the former official, '
            'later told the journalist George Packer. “A decision was not made.”'
        )
        doc = Document(
            doc_id="nytimes_test",
            source_path="/tmp/nytimes_test.pdf",
            file_type="pdf",
            pages=(PageChunk("nytimes_test", "/tmp/nytimes_test.pdf", 4, page_text, len(page_text)),),
        )
        draft = json.dumps({
            "summary": "Haass described an accretion and tipping point.",
            "claims": [
                {
                    "statement": "Richard Haass described the decision as an accretion and tipping point.",
                    "doc_id": "nytimes_test",
                    "page": 4,
                    "quote": "‘It was an accretion, a tipping point,’ Mr. Haass, the former official, later told the journalist George Packer. ‘A decision was not made.’",
                }
            ],
        })
        res = verify_draft(draft, [doc], min_claims=1)
        self.assertTrue(res.passed, res.feedback)
        self.assertEqual(res.verified_claims, 1)


class TestEngineAndReports(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = WORK_ROOT / self._testMethodName
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.docs = load_corpus([REPO_ROOT / "examples" / "sample_records"])

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_best_draft_retained_and_critic_triggered_on_round_3(self) -> None:
        good_partial = json.dumps({
            "summary": "Two verified claims",
            "claims": [
                {
                    "statement": "High TSH.",
                    "doc_id": "lab_panel_2026",
                    "page": 1,
                    "quote": "TSH (Thyroid Stimulating Hormone): 6.84 mIU/L (Ref: 0.45 - 4.50 mIU/L) [HIGH]",
                },
                {
                    "statement": "Low Vitamin D.",
                    "doc_id": "lab_panel_2026",
                    "page": 2,
                    "quote": "Vitamin D, 25-Hydroxy: 19 ng/mL (Ref: 30 - 100 ng/mL) [LOW]",
                },
            ],
        })
        broken_round2 = "not json at all"
        passing_round3 = json.dumps({
            "summary": "Three verified claims",
            "claims": [
                {
                    "statement": "High TSH.",
                    "doc_id": "lab_panel_2026",
                    "page": 1,
                    "quote": "TSH (Thyroid Stimulating Hormone): 6.84 mIU/L (Ref: 0.45 - 4.50 mIU/L) [HIGH]",
                },
                {
                    "statement": "Low Vitamin D.",
                    "doc_id": "lab_panel_2026",
                    "page": 2,
                    "quote": "Vitamin D, 25-Hydroxy: 19 ng/mL (Ref: 30 - 100 ng/mL) [LOW]",
                },
                {
                    "statement": "Resting HR 68 bpm.",
                    "doc_id": "consult_notes_2026",
                    "page": 2,
                    "quote": "No adverse cardiac symptoms reported; resting heart rate measured at 68 bpm.",
                },
            ],
        })
        client = _FakeClient([good_partial, broken_round2, passing_round3], ["Add cardiac finding from p2."])
        cfg = ResearchConfig(
            model="m-draft",
            critic_model="m-critic",
            max_attempts=4,
            min_claims=3,
            cooldown_seconds=0.0,
            use_caffeinate=False,
        )
        attempts, best, _ = run_research(
            client=client,
            docs=self.docs,
            query="Summarize labs and cardiac status",
            out_dir=self.tmp / "out",
            config=cfg,
        )
        self.assertEqual(len(attempts), 3)
        self.assertEqual(client.critic_calls, 1)
        self.assertTrue(attempts[0].is_new_best)
        self.assertFalse(attempts[1].is_new_best)  # broken attempt never overwrote best
        self.assertTrue(attempts[2].is_new_best)
        self.assertTrue(best.verification.passed)

        artifacts = write_all_reports(
            query="Summarize labs and cardiac status",
            attempts=attempts,
            best=best,
            docs=self.docs,
            config=cfg,
            out_dir=self.tmp / "out",
        )
        svg = Path(artifacts["chart_svg"]).read_text(encoding="utf-8")
        html_txt = Path(artifacts["dossier_html"]).read_text(encoding="utf-8")
        self.assertTrue(svg.startswith("<svg"))
        self.assertIn("</svg>", svg)
        self.assertIn("VERIFIED", html_txt)

    def test_duplicate_loop_breaker_triggers_restart(self) -> None:
        same_bad = json.dumps({
            "summary": "Stuck",
            "claims": [
                {
                    "statement": "Invented",
                    "doc_id": "lab_panel_2026",
                    "page": 1,
                    "quote": "Completely fabricated sentence that repeats forever.",
                }
            ],
        })
        client = _FakeClient([same_bad, same_bad, same_bad, same_bad])
        cfg = ResearchConfig(
            model="m-draft",
            critic_model="m-critic",
            max_attempts=4,
            min_claims=2,
            cooldown_seconds=0.0,
            use_caffeinate=False,
        )
        attempts, _, _ = run_research(
            client=client,
            docs=self.docs,
            query="Test duplicate breaker",
            out_dir=self.tmp / "dup_out",
            config=cfg,
        )
        self.assertEqual([a.mode for a in attempts], ["draft", "repair", "critic_repair", "restart"])
        self.assertTrue(attempts[1].duplicate)
        self.assertTrue(attempts[2].duplicate)

    def test_cli_demo_inspect_and_verify(self) -> None:
        out_dir = self.tmp / "demo_run"
        self.assertEqual(main(["demo", "--out", str(out_dir)]), 0)
        self.assertTrue((out_dir / "dossier.md").exists())
        self.assertTrue((out_dir / "dossier.html").exists())
        self.assertTrue((out_dir / "chart_progress.svg").exists())

        self.assertEqual(main(["inspect", str(REPO_ROOT / "examples" / "sample_records"), "--snippets"]), 0)

        bad_draft = self.tmp / "bad.json"
        bad_draft.write_text(
            json.dumps({
                "summary": "Bad",
                "claims": [{"statement": "Fake", "doc_id": "lab_panel_2026", "page": 1, "quote": "Not in doc at all."}],
            }),
            encoding="utf-8",
        )
        self.assertEqual(
            main(["verify", "--docs", str(REPO_ROOT / "examples" / "sample_records"), "--draft", str(bad_draft)]),
            2,
        )


if __name__ == "__main__":
    unittest.main()
