"""Offline tests: chunking, gold parsing, retrieval, judges. Run: python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import build_chunks, parse_sections  # noqa: E402
from rag.config import DATA_TXT, EVAL_XLSX, Config  # noqa: E402
from rag.evalset import extract_sections, load_items, retrieval_metrics  # noqa: E402
from rag.judge import GeminiJudge, HeuristicJudge, overall  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.retrieval import BM25  # noqa: E402

RAW = DATA_TXT.read_text(encoding="utf-8")


class ChunkingTests(unittest.TestCase):
    def test_sections_found(self):
        ids = [s.id for s in parse_sections(RAW)]
        for want in ("10.1", "5.2.7", "3.6.3", "4.4.4", "9.4", "9.4.1", "11.3.4", "2.2.10"):
            self.assertIn(want, ids)
        self.assertEqual(ids.count("5.3.5"), 2)          # the manual numbers two sections 5.3.5
        self.assertEqual(ids.count("6.3.3"), 1)          # "6.3.3 below may not cover..." is a sentence, not a heading
        for ch in range(2, 12):
            self.assertIn(str(ch), ids)

    def test_no_private_use_glyphs(self):
        for c in build_chunks(RAW):
            self.assertNotRegex(c.text, r"[-]")

    def test_breadcrumb_and_size(self):
        chunks = build_chunks(RAW, "section", 300, 50)
        c = next(c for c in chunks if c.sections == ("5.2.7",))
        self.assertIn("Section 5.2.7", c.text.splitlines()[0])
        self.assertLessEqual(max(x.words for x in chunks), 300 * 1.5 + 60)

    def test_fixed_matches_original_script_scale(self):
        chunks = build_chunks(RAW, "fixed", 1000, 200)
        self.assertTrue(30 <= len(chunks) <= 40)
        self.assertTrue(all(c.sections for c in chunks))

    def test_overlap_repeats_text(self):
        a = build_chunks(RAW, "section", 150, 40)
        b = build_chunks(RAW, "section", 150, 0)
        self.assertGreaterEqual(len(a), len(b))


class EvalSetTests(unittest.TestCase):
    def test_extract_sections(self):
        self.assertEqual(extract_sections("(Sections 5.2.4 and 5.2.7)"), ["5.2.4", "5.2.7"])
        self.assertEqual(extract_sections("seven days (9.3.5a); and (9.3.1, 9.3.4)"), ["9.3.5", "9.3.1", "9.3.4"])
        self.assertEqual(extract_sections("(Code of Conduct, Section 9)"), ["9.4"])
        self.assertEqual(extract_sections("no citation here, 24 days"), [])

    def test_sheet_loads_57(self):
        items = load_items(EVAL_XLSX)
        self.assertEqual(len(items), 57)
        self.assertEqual(sum(i.abstain for i in items), 3)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = RAGPipeline(Config(top_k=5))

    def test_dense_finds_carry_forward(self):
        r = self.pipe.retriever.retrieve("How many leave days can be carried forward to next year?")
        self.assertTrue(any("5.2.7" in c.sections for c in r.chunks))

    def test_bm25_ranks_resignation(self):
        chunks = build_chunks(RAW)
        top = BM25([c.text for c in chunks]).top("notice period for resignation of staff on probation", 3)
        self.assertTrue(any("10.1" in chunks[i].sections for i, _ in top))

    def test_metrics(self):
        it = next(i for i in load_items(EVAL_XLSX) if i.n == 5)
        known = {s for c in self.pipe.chunks for s in c.sections}
        r = self.pipe.retriever.retrieve(it.question)
        m = retrieval_metrics(it, r.chunks, known)
        self.assertTrue(m["scored"] and m["any_hit"])

    def test_answer_has_citation_and_costs(self):
        a = self.pipe.ask("What is the maximum sick leave on full pay?")
        self.assertIn("Section", a.response)
        self.assertGreater(a.projected_cost_usd, 0)


class JudgeTests(unittest.TestCase):
    j = HeuristicJudge()

    def test_good_answer_scores_high(self):
        exp = "Seven (7) days' written notice of non-confirmation, or payment in lieu of notice. (Section 3.6.3)"
        good = self.j.judge("q", exp, "7 days written notice or payment in lieu of notice (Section 3.6.3).")
        bad = self.j.judge("q", exp, "Four weeks notice must be given (Section 10.1).")
        self.assertGreater(good.score, 8)
        self.assertLess(bad.score, good.score - 3)

    def test_abstention(self):
        exp = "Not specified in the document. The manual never expands the acronym."
        self.assertEqual(self.j.judge("q", exp, "Not specified in the manual.").correctness, 5)
        self.assertEqual(self.j.judge("q", exp, "GESCI stands for Global e-Schools Initiative (Section 1).").correctness, 0)

    def test_overall_weights(self):
        self.assertEqual(overall(5, 5, 5), 10)
        self.assertEqual(overall(0, 0, 0), 0)
        self.assertEqual(overall(5, 0, 0), 6.0)

    def test_gemini_json_parse(self):
        d = GeminiJudge.parse('```json\n{"correctness": 4, "citations": 5, "conciseness": 7, "justification": "ok"}\n```')
        self.assertEqual((d["correctness"], d["citations"], d["conciseness"]), (4, 5, 5))   # clamped to 0-5


if __name__ == "__main__":
    unittest.main()
