# Multi-Agent AI Research & Decision Intelligence Platform

[**Live demo on Vercel**](https://multi-agent-research-brown.vercel.app/) · Ask questions about the sample documents and explore citations, agent traces, and evaluation results.

A fully runnable, multi-agent Retrieval-Augmented Generation (RAG) platform for
research and decision support. It combines hybrid (BM25 + vector) retrieval,
reranking, six specialized agents, tool calling, citation generation, claim
verification, confidence estimation, conversational memory, an evaluation
dashboard, and full observability — all wrapped in a Streamlit UI.

**It runs completely offline, with zero API keys**, using a deterministic
local extractive synthesis engine. If you add an OpenAI or Anthropic API key
to `.env`, the platform automatically upgrades to using that LLM for
synthesis and critique instead.

---

## Features

- **Multi-agent architecture** — `ResearchAgent`, `DataAnalysisAgent`,
  `CalculationAgent`, `SynthesisAgent`, `CriticAgent`, and
  `VerificationAgent`, coordinated by an `Orchestrator`.
- **Advanced RAG** — hybrid BM25 (sparse/lexical) + TF-IDF vector
  (dense-style/semantic) retrieval with score fusion, followed by a
  reranking stage.
- **Document ingestion** — PDF, DOCX, TXT, Markdown, and CSV, with
  paragraph-aware chunking and configurable overlap.
- **Tool calling** — a `ToolRegistry` with a safe AST-based calculator, CSV
  statistics tool, local corpus search, and a stubbed external web-search
  tool (disabled by default, no key required).
- **Citation generation** — every retrieved passage gets a numbered,
  de-duplicated citation with source, type, and snippet.
- **Claim verification** — each sentence of the synthesized answer is
  checked against retrieved evidence (TF-IDF cosine + lexical overlap) and
  labeled SUPPORTED / PARTIALLY_SUPPORTED / UNSUPPORTED.
- **Confidence estimation** — retrieval quality, claim support ratio, and
  critic feedback are combined into a single 0–100 score and Low/Medium/High
  category.
- **Conversational memory** — session-scoped turn history feeds context into
  follow-up queries.
- **Evaluation dashboard** — runs the full pipeline over a labelled QA set
  and reports precision@k, recall@k, MRR, citation coverage, claim support
  rate, confidence, and latency, with charts.
- **Observability** — every agent step, tool call, and LLM call is captured
  as a structured trace event (span, name, status, duration, input/output
  summary) and viewable in the UI or as raw JSON.

---

## Project layout

```
multi-agent-research-platform/
├── app.py                     # Streamlit UI
├── config.py                  # Central settings (env-driven)
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   ├── sample_docs/           # Bundled sample PDF/DOCX/TXT/MD/CSV
│   └── eval/qa_eval.json      # Labelled evaluation set
├── scripts/
│   ├── ingest_sample_data.py  # Build & persist the index from sample docs
│   └── create_sample_pdf.py   # Generates the bundled sample PDF
├── src/
│   ├── ingestion/              # loaders.py, chunker.py, pipeline.py
│   ├── retrieval/               # bm25_retriever, vector_retriever, reranker,
│   │                             hybrid_retriever, vector_store
│   ├── agents/                  # research/data_analysis/calculation/
│   │                             synthesis/critic/verification + orchestrator
│   ├── tools/                   # calculator, stats, search, tool_registry
│   ├── citations/                citation_manager.py
│   ├── verification/            claim_verifier.py, confidence_estimator.py
│   ├── memory/                  conversation_memory.py
│   ├── evaluation/              metrics.py, evaluator.py
│   ├── observability/           tracer.py, logger.py
│   ├── llm/                     client.py (OpenAI / Anthropic / local)
│   └── utils/                   helpers.py
└── tests/                      # pytest suite (43 tests)
```

---

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment (optional)

```bash
cp .env.example .env
```

By default `LLM_PROVIDER=local`, so **no API key is required** — the
platform runs entirely offline using a deterministic extractive synthesis
engine. To use a real LLM, set `LLM_PROVIDER=openai` or `anthropic` in `.env`
and fill in the matching API key.

### 3. Ingest the sample data

```bash
python scripts/ingest_sample_data.py
```

This builds and saves the hybrid retrieval index to `data/index/default.pkl`
(git-ignored; rebuilt on demand). You can also do this from inside the app.

### 4. Run the app

```bash
streamlit run app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`). Use the
sidebar to ingest the bundled sample data or upload your own PDF / DOCX / TXT
/ Markdown / CSV files, then ask questions in the **Research Chat** tab.

### 5. Run the tests

```bash
pytest tests/ -v
```

---

## How a query flows through the system

1. **ResearchAgent** runs hybrid BM25 + TF-IDF vector retrieval, fuses the
   scores, reranks the candidates, and registers citations.
2. **DataAnalysisAgent** runs only when the query is data-oriented and CSV
   evidence was retrieved; it summarizes numeric columns via the stats tool.
3. **CalculationAgent** runs only when the query contains an explicit
   arithmetic expression or trigger phrase ("calculate", "what is X + Y");
   it evaluates the expression via a sandboxed AST calculator (no `eval`).
4. **SynthesisAgent** builds a structured evidence prompt and calls the LLM
   (real provider or local engine) to produce a cited answer.
5. **CriticAgent** applies deterministic rule-based checks (uncited
   sentences, missing evidence, empty answers) plus optional LLM commentary.
6. **VerificationAgent** runs claim-level verification against the evidence
   and computes the final confidence score.
7. The **Orchestrator** records every step in a `Tracer`, updates
   conversational memory, and returns a single `AgentPipelineResult`.

All of this is visible in the **System Trace** tab after any query.

---

## Notes on the "local" (offline) mode

To keep this project genuinely runnable without any API keys, secrets, or
downloaded neural network weights (no embedding-model or cross-encoder
downloads required), retrieval uses BM25 + TF-IDF cosine similarity instead
of a hosted embedding API, and generation falls back to a deterministic
extractive engine that composes answers directly from the highest-scoring
retrieved sentences. This is intentionally conservative and inspectable —
every offline-mode claim in an answer traces directly back to a specific
source chunk. Wiring in `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` swaps in a
real LLM for richer, more fluent synthesis and critique without touching any
other part of the pipeline.

---

## Security & configuration notes

- No API keys or secrets are included in this repository. Copy
  `.env.example` to `.env` and fill in your own keys if you want to use a
  hosted LLM provider.
- The calculator tool uses a restricted AST evaluator (no `eval`/`exec`) and
  only allows a small whitelist of arithmetic operators and math functions.
- The external web-search tool is a disabled stub by default — no outbound
  network calls are made unless you wire in a real search API and key.

## License

Provided as-is for evaluation and educational purposes.
