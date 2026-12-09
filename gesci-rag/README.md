# GESCI HR Manual — RAG system, evaluation and experiments

A retrieval-augmented question-answering system over the *GESCI Human Resource Policies and Procedures Manual (2018)*:
chunk → embed → store (Pinecone) → retrieve → answer with section citations → LLM-judge against the 57 expected answers →
experiments on top-K, chunk size/overlap, embedding dimension and retrieval strategy, compared on quality, cost and latency.

> **Read this first — what has and has not been run.**
> The environment this repo was built in could not reach Google (Gemini) or Pinecone and had no LLM API key. So:
> * **Gemini embeddings, Pinecone, the Gemini generator and the Gemini LLM judge are fully implemented but were only exercised
>   against stub SDKs** (`tests/test_api_paths.py`), never against the live services. Run the 3-question smoke test below first.
> * **Every number in `results/` comes from the offline backend**: TF-IDF→SVD ("LSA") vectors in an in-memory store, an
>   *extractive* answerer (selects sentences, no LLM) and a *heuristic* judge (fact/citation overlap). They are labelled
>   `heuristic` in the spreadsheet. **They are not LLM-judge scores** and the answers are not what a Gemini generator would write.
>   The retrieval metrics (hit@k, MRR) are real and independent of the generator; the answer-quality columns are a rough floor.

## Quick start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests            # 18 offline tests

# 1) offline, no keys: whole pipeline + the 57-question evaluation
python -m rag.evaluate --name baseline-offline -v

# 2) the real stack (needs GOOGLE_API_KEY and PINECONE_API_KEY in .env — copy .env.example)
python -m rag.ingest   --embed-backend gemini --store pinecone --embed-dim 768          # builds/loads the Pinecone index
python -m rag.evaluate --embed-backend gemini --store pinecone --generator gemini --judge gemini \
                       --embed-dim 768 --name baseline-gemini --limit 3 -v              # smoke test on 3 questions
python -m rag.evaluate --embed-backend gemini --store pinecone --generator gemini --judge gemini \
                       --embed-dim 768 --name baseline-gemini                           # all 57 → results/Gesci_RAG_Evaluation_baseline-gemini.xlsx

# 3) experiments (one factor at a time around the baseline)
python -m rag.experiments --list
python -m rag.experiments --embed-backend gemini --store pinecone --dims 256,768,1536,3072 --tag gemini      # retrieval comparison, no LLM spend
python -m rag.experiments --embed-backend gemini --store pinecone --generator gemini --judge gemini \
                          --only baseline,topk-3,strategy-hybrid,chunk-150-30 --tag gemini-llm              # LLM answers+judge for the finalists
python -m rag.plot results/experiments_gemini.json
```

The original `index.py` had a syntax error (the record dict in the upsert loop was never closed) and used fixed 1000-word
windows with no section metadata. It now just calls `rag.ingest`. `python index.py` builds the Gemini + Pinecone index.

## Design

| Stage | Choice | Why |
|---|---|---|
| Chunking | Split on the manual's own numbered headings (`5.2.7 Carry forward of leave`); keep a section whole if ≤ ~390 words, otherwise window on sentence boundaries (default 300 words, 50 overlap); fold heading-only parents (e.g. `8.1`) into the next section; prefix each chunk with `[Chapter 5: … \| Section 5.2.7 …]` | The questions are about specific clauses and the answer must cite a section. Headings in the embedded text help matching, and every chunk carries the section ids it contains. The original 1000/200 windows mix 3–6 sections per chunk. |
| Parser quirks handled | glued headings (`10.1Resignation`), the duplicate `5.3.5`, a sentence that starts `6.3.3 below…`, wrapped chapter titles, Word bullet glyphs, and the unnumbered *Code of Conduct / OFFENCES* block (given id `9.4`, which is how the evaluation sheet cites it) | covered by `tests/test_core.py` |
| Embeddings | `gemini-embedding-001`, `RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for questions, Matryoshka dimension configurable, vectors L2-normalised (required below 3072 dims) | the stack in the original script. Offline stand-in: TF-IDF(1–2-gram) → truncated SVD with the same configurable dimension. |
| Store | Pinecone serverless, cosine. One index per dimension (an index has a fixed dimension), one namespace per chunking config, ingestion skipped when the namespace is already populated | experiments never overwrite each other and re-runs cost nothing. Offline: numpy cosine. |
| Retrieval | `dense`, `bm25` (own implementation), `hybrid` (reciprocal-rank fusion of both), optional ±N neighbour windows of the same section | strategies compared in the experiments |
| Generation | Gemini, temperature 0, system prompt: answer only from the passages, ≤4 sentences, cite `(Section X.Y)`, say "Not specified in the manual." when absent, flag contradictions. Offline: extractive sentence picker. | the sheet rewards cited sections, conciseness and correct refusals (Q52–54), and the manual contains a drafting error the answer should flag (Q50 "Gaskin") |
| Judge | Gemini, temperature 0, JSON output: correctness, citations, conciseness (0–5 each) + justification. Overall /10 = 10·(0.60·correctness + 0.25·citations + 0.15·conciseness)/5, computed in code so the weighting is explicit. Offline: heuristic judge returning the same fields. | `rag/judge.py` holds the exact rubric prompt |
| Retrieval metrics | gold sections are parsed out of each expected answer ("(Sections 5.2.4 and 5.2.7)"). `hit@k (any)` = a retrieved chunk contains one gold section, `hit@k (all)` = all of them, `MRR` = rank of the first gold chunk, `ctx recall` = share of the expected answer's numbers/terms present in the retrieved text. Gold ids that don't exist in the manual are ignored; 3 abstention questions are excluded. | measures retrieval separately from generation, with no LLM needed |

## Results (offline backend — see the box at the top)

57 questions · 172 chunks (avg 189 words) · baseline = section chunks 300/50, k=5, dense, 128-dim LSA vectors.
Full table: [`results/experiments_offline.md`](results/experiments_offline.md) / `.csv`. Per-question answers, justifications and
retrieved sections for the baseline: [`results/Gesci_RAG_Evaluation_baseline-offline.xlsx`](results/Gesci_RAG_Evaluation_baseline-offline.xlsx).

![retrieval quality vs cost](results/experiments_offline.png)

| config | chunks | k | ctx words | hit@k (any) | hit@k (all) | MRR | ctx recall | score /10 (±se) | retrieve ms | $/100 q (proj.) | Δhit vs base | Δscore vs base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `baseline` | 172 | 5 | 1022 | 0.963 | 0.907 | 0.890 | 0.902 | 6.82 (±0.28) | 2.6 | 0.146 | +0.000 | +0.00 |
| `topk-1` | 172 | 1 | 232 | 0.852 | 0.667 | 0.852 | 0.709 | 6.21 (±0.37) | 2.6 | 0.067 | -0.111 | -0.61 |
| `topk-3` | 172 | 3 | 629 | 0.944 | 0.889 | 0.886 | 0.875 | 6.82 (±0.30) | 2.6 | 0.107 | -0.019 | -0.00 |
| `topk-8` | 172 | 8 | 1630 | 0.963 | 0.926 | 0.890 | 0.915 | 6.74 (±0.26) | 2.6 | 0.207 | +0.000 | -0.08 |
| `topk-12` | 172 | 12 | 2393 | 0.981 | 0.926 | 0.892 | 0.924 | 6.61 (±0.26) | 2.6 | 0.284 | +0.018 | -0.21 |
| `chunk-150-30` | 302 | 5 | 667 | 0.944 | 0.907 | 0.872 | 0.878 | 6.99 (±0.28) | 2.5 | 0.111 | -0.019 | +0.17 |
| `chunk-600-100` | 144 | 5 | 1226 | 0.944 | 0.907 | 0.889 | 0.899 | 6.74 (±0.28) | 2.6 | 0.167 | -0.019 | -0.08 |
| `overlap-0` | 164 | 5 | 996 | 0.944 | 0.907 | 0.872 | 0.898 | 6.62 (±0.28) | 2.5 | 0.144 | -0.019 | -0.20 |
| `overlap-100` | 179 | 5 | 1045 | 0.944 | 0.907 | 0.878 | 0.896 | 6.59 (±0.29) | 2.1 | 0.149 | -0.019 | -0.23 |
| `fixed-1000-200-original` | 35 | 5 | 4983 | 1.000 | 0.963 | 0.906 | 0.940 | 5.64 (±0.27) | 1.1 | 0.541 | +0.037 | -1.18 |
| `fixed-1000-200-k1` | 35 | 1 | 1000 | 0.852 | 0.759 | 0.852 | 0.819 | 5.32 (±0.30) | 1.0 | 0.144 | -0.111 | -1.50 |
| `fixed-300-50` | 111 | 5 | 1497 | 1.000 | 0.926 | 0.899 | 0.915 | 6.12 (±0.28) | 1.9 | 0.194 | +0.037 | -0.70 |
| `dim-16` | 172 | 5 | 997 | 0.778 | 0.685 | 0.701 | 0.768 | 5.85 (±0.35) | 0.8 | 0.144 | -0.185 | -0.97 |
| `dim-32` | 172 | 5 | 1006 | 0.889 | 0.796 | 0.808 | 0.825 | 6.50 (±0.32) | 1.0 | 0.145 | -0.074 | -0.32 |
| `dim-64` | 172 | 5 | 1043 | 0.926 | 0.870 | 0.847 | 0.875 | 6.64 (±0.30) | 1.4 | 0.148 | -0.037 | -0.18 |
| `strategy-bm25` | 172 | 5 | 1134 | 0.981 | 0.926 | 0.926 | 0.903 | 6.58 (±0.27) | 0.2 | 0.157 | +0.018 | -0.24 |
| `strategy-hybrid` | 172 | 5 | 1106 | 0.981 | 0.926 | 0.917 | 0.911 | 6.71 (±0.26) | 2.5 | 0.155 | +0.018 | -0.11 |
| `hybrid-neighbors1` | 172 | 5 | 1418 | 0.981 | 0.926 | 0.917 | 0.913 | 6.71 (±0.26) | 2.7 | 0.186 | +0.018 | -0.11 |

`$/100 q (proj.)` is **projected**, not billed: query embedding + prompt tokens + an assumed 110-token answer at the prices in
`.env.example` (Gemini 3.x Flash is on promotional pricing until 31 Dec 2026, and Google's pricing pages were inconsistent between
models when I checked, so verify them). Token counts are estimated at 1.33 tokens per word. Indexing the baseline costs about
$0.0065 once (~43k tokens); the LLM judge adds roughly $0.08 per 100 questions. **Latency** in the table is local compute only
(1–3 ms); it says nothing about the network latency of Gemini/Pinecone, which the real runs will record in `retrieve_ms`/`total_ms`.

### What the offline sweep suggests

* **Top-K:** k=1 is clearly too few (hit@k 0.85, all-gold-sections 0.67). Going 3 → 5 → 8 adds little retrieval but cost grows
  linearly (0.107 → 0.146 → 0.207 $/100q). k=3–5 is the knee here. k=12 reaches 0.981 hit@k at nearly 2× the cost.
* **Chunking:** the original fixed 1000/200 windows have the best raw recall (hit@k 1.0, ctx recall 0.94) only because they hand
  the model ~5,000 words — **3.7× the baseline's cost**. At an equal ~1,000-word budget (`fixed-1000-200-k1`) it falls to 0.85
  hit@k. Section-aware 300/50 gets 0.96 for ~1,000 words, and 150/30 is cheaper still (667 words) for about the same recall.
* **Overlap:** 0 / 50 / 100 words are indistinguishable (±1 question) — section boundaries already provide natural splits.
* **Embedding dimension:** for the LSA stand-in, quality rises steeply from 16 → 64 dims and is best at the 128-dim baseline
  (I did not test higher). This says nothing about Gemini's Matryoshka dims (256–3072) — run the Gemini sweep for that.
* **Strategy:** BM25 and hybrid have the best MRR (0.93 / 0.92 vs 0.89) at essentially no extra cost; the manual is full of exact
  terms ("per diem", "probation"). The gap is one question, so treat it as a lean, not a result. Neighbour expansion added
  ~300 words of context and no gain.
* **Answer scores:** the heuristic scores differ by less than ~1 standard error between most configs (se ≈ 0.28). Only the
  fixed word windows and the 16-dim vectors separate clearly, and the windows mostly because the extractive answerer
  does worse when handed more text. Don't read much into them; the LLM runs are where answer quality gets measured.

## Honest limitations

* **No live LLM/API run** (see the top). Treat the Gemini/Pinecone paths as untested until the smoke test passes. Model
  names default to `gemini-3.6-flash` / `gemini-embedding-001` (override with env vars if your key serves different ones).
* **Abstention** (Q52–54: monthly salary, what GESCI stands for, per-diem/insurance limits) needs an LLM. The offline answerer
  scored 1/3 by accident of its overlap threshold; I deliberately did not tune a threshold on those three questions.
* **57 questions is small**, and the sweep is chosen and read on the same set, so differences of one or two questions are noise.
  No config was tuned on the sheet except the one alias below.
* **Gold sections are scraped from the expected answers**. The sheet cites `9.2.4` (doesn't exist; ignored), `9.4` (the unnumbered
  Offences block, which the chunker now exposes as 9.4) and "Section 9" for the Code of Conduct (aliased to 9.4 in
  `rag/evalset.py`). Q55 ("every 7-day period") needs 9 sections, so `hit@k (all)` is hard for it at any k.
* Section-hit is a property of the chunk, so bigger chunks look better; that is why `ctx recall` and context size are reported beside it.
* Manual quirks the answerer should surface: "Gaskin" in §11.1, two sections numbered 5.3.5, §9.3.6 pointing to a non-existent 9.2.4.

## Security note

The zip you uploaded contained a `.env` with live-looking Google and Pinecone keys. **It is not copied into this repo and
`.gitignore` excludes it.** If that file was ever pushed, emailed or shared, rotate both keys.

## Layout

```
rag/chunking.py     section parser + section-aware / fixed chunkers
rag/embeddings.py   LocalEmbedder (TF-IDF+SVD) and GeminiEmbedder
rag/stores.py       LocalStore and PineconeStore
rag/retrieval.py    BM25, dense, hybrid (RRF), neighbour expansion
rag/generation.py   GeminiGenerator (+ system prompt) and ExtractiveGenerator
rag/judge.py        GeminiJudge (rubric prompt), HeuristicJudge, context_recall
rag/evalset.py      sheet loader, gold-section parsing, retrieval metrics
rag/pipeline.py     RAGPipeline: index + ask() with latency/token/cost accounting
rag/evaluate.py     CLI: run 57 questions → xlsx/csv/json      rag/ingest.py   CLI: build the index
rag/experiments.py  CLI: one-factor sweeps → csv/md/json       rag/plot.py     chart
tests/              18 offline tests (chunking, gold parsing, retrieval, judges, stubbed Gemini/Pinecone paths)
data/               Gesci_Project.txt, Gesci_RAG_Evaluation.xlsx      results/   offline outputs
```
