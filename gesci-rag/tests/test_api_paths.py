"""Exercise the Gemini and Pinecone code paths with stub SDKs (no network, no keys). These check OUR call structure and
response parsing; they cannot prove the real SDKs accept it - run `python -m rag.evaluate --limit 3 ...` with keys for that."""
import sys
import types as pytypes
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402


def _install_stub_sdks():
    genai = pytypes.ModuleType("google.genai")
    gtypes = pytypes.ModuleType("google.genai.types")
    gtypes.EmbedContentConfig = lambda **kw: NS(**kw)
    gtypes.GenerateContentConfig = lambda **kw: NS(**kw)
    genai.types = gtypes
    google = sys.modules.get("google") or pytypes.ModuleType("google")
    google.genai = genai
    sys.modules.update({"google": google, "google.genai": genai, "google.genai.types": gtypes})

    pc = pytypes.ModuleType("pinecone")
    pc.ServerlessSpec = lambda **kw: NS(**kw)
    pc.Pinecone = object
    sys.modules["pinecone"] = pc


_install_stub_sdks()

from rag.chunking import build_chunks  # noqa: E402
from rag.config import DATA_TXT, Config  # noqa: E402
from rag.embeddings import GeminiEmbedder  # noqa: E402
from rag.generation import GeminiGenerator  # noqa: E402
from rag.judge import GeminiJudge  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.stores import PineconeStore  # noqa: E402


class FakeModels:
    def __init__(self, dim=8):
        self.dim, self.embed_calls, self.gen_calls = dim, [], []

    def embed_content(self, model, contents, config):
        self.embed_calls.append((model, len(contents), config.task_type, config.output_dimensionality))
        rng = np.random.default_rng(abs(hash(tuple(contents))) % (2 ** 32))
        return NS(embeddings=[NS(values=list(rng.normal(size=config.output_dimensionality))) for _ in contents])

    def generate_content(self, model, contents, config):
        self.gen_calls.append((model, config, contents))
        if getattr(config, "response_mime_type", None) == "application/json":
            txt = '{"correctness": 4, "citations": 5, "conciseness": 4, "justification": "fine"}'
        else:
            txt = "Four weeks (Section 10.1)."
        return NS(text=txt, usage_metadata=NS(prompt_token_count=900, candidates_token_count=20, thoughts_token_count=30))


class FakePinecone:
    def __init__(self):
        self.indexes, self.data = {}, {}

    def has_index(self, name):
        return name in self.indexes

    def create_index(self, name, dimension, metric, spec):
        self.indexes[name] = dimension

    def describe_index(self, name):
        return NS(status={"ready": True})

    def Index(self, name):
        outer = self

        class Idx:
            def upsert(self, vectors, namespace):
                outer.data.setdefault(namespace, {}).update({v["id"]: v for v in vectors})

            def describe_index_stats(self):
                return NS(namespaces={k: {"vector_count": len(v)} for k, v in outer.data.items()})

            def query(self, vector, top_k, namespace, include_metadata):
                v = np.asarray(vector)
                sc = sorted(((float(np.dot(v, np.asarray(r["values"]))), i) for i, r in outer.data[namespace].items()),
                            reverse=True)[:top_k]
                return NS(matches=[NS(id=i, score=s) for s, i in sc])
        return Idx()


class ApiPathTests(unittest.TestCase):
    def test_embedder_task_types_dim_and_normalisation(self):
        fm = FakeModels()
        e = GeminiEmbedder(dim=16, client=NS(models=fm))
        docs = e.fit_docs(["a b c"] * 120)
        q = e.embed_query("hello")
        self.assertEqual(docs.shape, (120, 16))
        self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=5)
        self.assertEqual([c[1] for c in fm.embed_calls], [50, 50, 20, 1])        # batched
        self.assertEqual(fm.embed_calls[0][2], "RETRIEVAL_DOCUMENT")
        self.assertEqual(fm.embed_calls[-1][2], "RETRIEVAL_QUERY")
        self.assertEqual(fm.embed_calls[0][3], 16)

    def test_generator_and_judge_usage(self):
        fm = FakeModels()
        chunks = build_chunks(DATA_TXT.read_text(encoding="utf-8"))[:2]
        g = GeminiGenerator(client=NS(models=fm)).generate("notice?", chunks)
        self.assertEqual((g.input_tokens, g.output_tokens), (900, 50))            # thinking tokens billed as output
        self.assertIn("Context passages", fm.gen_calls[0][2])                      # the prompt really carries the chunks
        self.assertIn(chunks[0].text[:40], fm.gen_calls[0][2])
        j = GeminiJudge(client=NS(models=fm)).judge("q", "exp", "resp")
        self.assertEqual((j.correctness, j.citations, j.conciseness), (4, 5, 4))
        self.assertEqual(j.judge_type, "gemini")

    def test_pinecone_roundtrip_and_reuse(self):
        pc = FakePinecone()
        fm = FakeModels()
        cfg = Config(embed_backend="gemini", store_backend="pinecone", embed_dim=16, top_k=3)
        emb = GeminiEmbedder(dim=16, client=NS(models=fm))
        store = PineconeStore(16, cfg.chunk_signature, client=pc)
        p = RAGPipeline(cfg, embedder=emb, store=store, generator=GeminiGenerator(client=NS(models=fm)))
        self.assertEqual(pc.indexes, {"gesci-rag-16": 16})
        self.assertFalse(p.reused_index)
        a = p.ask("How long is notice?")
        self.assertEqual(len(a.chunks), 3)
        self.assertIsNotNone(a.actual_cost_usd)
        n_embed_before = len(fm.embed_calls)
        # a second pipeline over the same namespace must not re-embed the documents
        p2 = RAGPipeline(cfg, embedder=GeminiEmbedder(dim=16, client=NS(models=fm)),
                         store=PineconeStore(16, cfg.chunk_signature, client=pc),
                         generator=GeminiGenerator(client=NS(models=fm)))
        self.assertTrue(p2.reused_index)
        self.assertEqual(p2.index_cost_usd, 0.0)
        self.assertEqual(len(fm.embed_calls), n_embed_before)


if __name__ == "__main__":
    unittest.main()
