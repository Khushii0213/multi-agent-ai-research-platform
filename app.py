"""
Streamlit UI for the Multi-Agent AI Research & Decision Intelligence Platform.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import SAMPLE_DOCS_DIR, UPLOADS_DIR, settings
from src.agents.orchestrator import Orchestrator
from src.evaluation.evaluator import load_eval_set, run_evaluation
from src.ingestion.pipeline import IngestionPipeline
from src.memory.conversation_memory import ConversationMemory
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import VectorStore

st.set_page_config(
    page_title="Multi-Agent Research & Decision Intelligence Platform",
    page_icon="🧠",
    layout="wide",
)

# --------------------------------------------------------------------------- state
def _init_state():
    if "store" not in st.session_state:
        store = VectorStore()
        store.load("default")  # no-op if not present yet
        st.session_state.store = store
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = IngestionPipeline(st.session_state.store)
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory()
    if "orchestrator" not in st.session_state or st.session_state.get("_orch_store_id") != id(
        st.session_state.store
    ):
        st.session_state.orchestrator = Orchestrator(HybridRetriever(st.session_state.store))
        st.session_state._orch_store_id = id(st.session_state.store)
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "chat_log" not in st.session_state:
        st.session_state.chat_log = []
    if "eval_report" not in st.session_state:
        st.session_state.eval_report = None


_init_state()


def _refresh_orchestrator():
    st.session_state.orchestrator = Orchestrator(HybridRetriever(st.session_state.store))
    st.session_state._orch_store_id = id(st.session_state.store)


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🧠 Control Panel")

    provider = settings.effective_llm_provider
    badge = {"local": "🟡 Local (offline, no API key)", "openai": "🟢 OpenAI", "anthropic": "🟢 Anthropic"}
    st.markdown(f"**LLM engine:** {badge.get(provider, provider)}")
    st.caption(
        "Running without API keys uses a deterministic, fully offline "
        "extractive synthesis engine. Add a key to .env to use OpenAI or "
        "Anthropic instead."
    )

    st.divider()
    st.subheader("Knowledge Base")
    n_chunks = len(st.session_state.store.chunks)
    n_docs = len({c.doc_id for c in st.session_state.store.chunks})
    st.metric("Indexed chunks", n_chunks)
    st.metric("Indexed documents", n_docs)

    if st.button("📥 Ingest bundled sample data", use_container_width=True):
        with st.spinner("Ingesting sample documents..."):
            st.session_state.pipeline.ingest_directory(SAMPLE_DOCS_DIR)
            st.session_state.store.save("default")
            _refresh_orchestrator()
        st.success("Sample data ingested.")
        st.rerun()

    uploaded = st.file_uploader(
        "Upload documents (PDF, DOCX, TXT, MD, CSV)",
        type=["pdf", "docx", "txt", "md", "markdown", "csv"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("📤 Ingest uploaded files", use_container_width=True):
        paths = []
        for f in uploaded:
            dest = UPLOADS_DIR / f.name
            dest.write_bytes(f.getbuffer())
            paths.append(dest)
        with st.spinner(f"Ingesting {len(paths)} file(s)..."):
            st.session_state.pipeline.ingest_paths(paths)
            st.session_state.store.save("default")
            _refresh_orchestrator()
        st.success(f"Ingested {len(paths)} file(s).")
        st.rerun()

    st.divider()
    if st.button("🗑️ Clear conversation memory", use_container_width=True):
        st.session_state.memory.clear()
        st.session_state.chat_log = []
        st.rerun()

# --------------------------------------------------------------------------- tabs
tab_chat, tab_ingest, tab_dashboard, tab_trace, tab_settings = st.tabs(
    ["💬 Research Chat", "📚 Document Ingestion", "📊 Evaluation Dashboard",
     "🔍 System Trace", "⚙️ Settings"]
)

# ------------------------------------------------------------------------- Chat tab
with tab_chat:
    st.header("Multi-Agent Research Chat")
    st.caption(
        "Research → Data Analysis → Calculation → Synthesis → Critic → Verification"
    )

    if n_chunks == 0:
        st.info("No documents are indexed yet. Ingest the sample data or upload your own from the sidebar.")

    query = st.text_input("Ask a research or decision-support question", key="query_input",
                           placeholder="e.g. What is retrieval-augmented generation and why is hybrid retrieval used?")
    col_a, col_b = st.columns([1, 5])
    run_clicked = col_a.button("Run", type="primary")

    if run_clicked and query.strip():
        with st.spinner("Running multi-agent pipeline..."):
            t0 = time.time()
            result = st.session_state.orchestrator.run(query.strip(), memory=st.session_state.memory)
            elapsed = round((time.time() - t0) * 1000, 1)
        st.session_state.last_result = result
        st.session_state.chat_log.append({"query": query.strip(), "result": result, "latency_ms": elapsed})

    for entry in reversed(st.session_state.chat_log[-10:]):
        result = entry["result"]
        with st.container(border=True):
            st.markdown(f"**You:** {entry['query']}")
            st.markdown(f"**Assistant:** {result.answer}")

            conf = result.confidence
            color = {"High": "green", "Medium": "orange", "Low": "red"}.get(conf.category, "gray") if conf else "gray"
            c1, c2, c3 = st.columns(3)
            if conf:
                c1.markdown(f"**Confidence:** :{color}[{conf.category} ({conf.score}%)]")
            c2.markdown(f"**Sources cited:** {len(result.citations)}")
            c3.markdown(f"**Latency:** {entry['latency_ms']} ms")

            if result.data_analysis:
                with st.expander("📈 Data analysis findings"):
                    st.text(result.data_analysis)
            if result.calculation:
                with st.expander("🧮 Calculation"):
                    st.text(result.calculation)

            if result.citations:
                with st.expander("📎 Citations / sources"):
                    for c in result.citations:
                        st.markdown(f"**{c.marker}** *{c.title}* ({c.doc_type}, score={c.score})")
                        st.caption(c.snippet)

            if result.claim_verdicts:
                with st.expander("✅ Claim verification"):
                    verdict_color = {"SUPPORTED": "green", "PARTIALLY_SUPPORTED": "orange", "UNSUPPORTED": "red"}
                    for v in result.claim_verdicts:
                        col = verdict_color.get(v.verdict, "gray")
                        st.markdown(f":{col}[**{v.verdict}**] ({v.support_score}) — {v.claim}")

            if result.critique and (result.critique.issues or result.critique.llm_commentary):
                with st.expander("🧐 Critic feedback"):
                    for issue in result.critique.issues:
                        st.markdown(f"- ⚠️ {issue}")
                    if result.critique.llm_commentary:
                        st.caption(result.critique.llm_commentary)

# --------------------------------------------------------------------- Ingestion tab
with tab_ingest:
    st.header("Document Ingestion")
    st.caption("Supported formats: PDF, DOCX, TXT, Markdown, CSV. Files are chunked and indexed for hybrid retrieval.")

    st.subheader("Sample documents bundled with this platform")
    sample_files = sorted(SAMPLE_DOCS_DIR.glob("*"))
    st.dataframe(
        pd.DataFrame({"file": [f.name for f in sample_files], "type": [f.suffix.lstrip(".") for f in sample_files]}),
        use_container_width=True, hide_index=True,
    )
    if st.button("Ingest sample documents now"):
        with st.spinner("Ingesting..."):
            chunks = st.session_state.pipeline.ingest_directory(SAMPLE_DOCS_DIR)
            st.session_state.store.save("default")
            _refresh_orchestrator()
        st.success(f"Ingested {len(chunks)} chunk(s) from sample documents.")
        st.rerun()

    st.divider()
    st.subheader("Indexed document inventory")
    if st.session_state.store.chunks:
        rows = []
        for c in st.session_state.store.chunks:
            rows.append({"doc_id": c.doc_id, "title": c.title, "type": c.doc_type, "chunk_index": c.chunk_index,
                         "chars": len(c.text)})
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.bar_chart(df.groupby("doc_id").size().rename("chunks"))
    else:
        st.info("No documents indexed yet.")

# -------------------------------------------------------------------- Dashboard tab
with tab_dashboard:
    st.header("Evaluation Dashboard")
    st.caption("Runs the full agent pipeline over a small labelled QA evaluation set and reports retrieval + answer-quality metrics.")

    eval_set = load_eval_set()
    st.write(f"Loaded evaluation set with **{len(eval_set)}** labelled queries.")

    if st.button("▶️ Run evaluation", type="primary", disabled=(len(st.session_state.store.chunks) == 0)):
        with st.spinner("Running evaluation over the labelled QA set..."):
            report = run_evaluation(st.session_state.orchestrator, k=4, eval_set=eval_set)
        st.session_state.eval_report = report

    if st.session_state.eval_report is not None:
        report = st.session_state.eval_report
        agg = report.aggregate()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Avg Precision@k", agg.get("avg_precision_at_k", 0))
        m2.metric("Avg Recall@k", agg.get("avg_recall_at_k", 0))
        m3.metric("Avg MRR", agg.get("avg_mrr", 0))
        m4.metric("Avg Confidence", f"{agg.get('avg_confidence', 0)}%")

        m5, m6, m7 = st.columns(3)
        m5.metric("Avg Citation Coverage", agg.get("avg_citation_coverage", 0))
        m6.metric("Avg Claim Support Rate", agg.get("avg_claim_support_rate", 0))
        m7.metric("Avg Latency", f"{agg.get('avg_latency_ms', 0)} ms")

        case_rows = [
            {
                "query": c.query,
                "precision@k": c.precision_at_k,
                "recall@k": c.recall_at_k,
                "mrr": c.mrr,
                "citation_coverage": c.citation_coverage,
                "claim_support_rate": c.claim_support_rate,
                "confidence": c.confidence,
                "latency_ms": c.latency_ms,
            }
            for c in report.cases
        ]
        case_df = pd.DataFrame(case_rows)
        st.dataframe(case_df, use_container_width=True, hide_index=True)

        if not case_df.empty:
            fig = px.bar(case_df, x="query", y=["precision@k", "recall@k", "claim_support_rate"],
                         barmode="group", title="Per-query retrieval & grounding metrics")
            fig.update_layout(xaxis_title="", legend_title="Metric")
            st.plotly_chart(fig, use_container_width=True)

            fig2 = px.bar(case_df, x="query", y="confidence", title="Confidence score per query",
                          color="confidence", color_continuous_scale="RdYlGn", range_color=(0, 100))
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Click 'Run evaluation' to populate the dashboard.")

# ------------------------------------------------------------------------ Trace tab
with tab_trace:
    st.header("System Trace / Observability")
    st.caption("Structured execution trace of every agent step, tool call, and LLM invocation for the most recent query.")

    result = st.session_state.last_result
    if result is None:
        st.info("Run a query in the Research Chat tab to see its execution trace here.")
    else:
        st.subheader(f"Trace for: \"{result.query}\"")
        st.caption(f"Run ID: {result.run_id} · {len(result.trace)} event(s)")

        trace_rows = []
        for ev in result.trace:
            trace_rows.append({
                "span": ev["span"], "name": ev["name"], "status": ev["status"],
                "duration_ms": ev.get("duration_ms"), "input": (ev.get("input_summary") or "")[:80],
                "output": (ev.get("output_summary") or "")[:80],
            })
        trace_df = pd.DataFrame(trace_rows)
        st.dataframe(trace_df, use_container_width=True, hide_index=True)

        top_level = [e for e in result.trace if e.get("duration_ms")]
        if top_level:
            tdf = pd.DataFrame([{"name": e["name"], "duration_ms": e["duration_ms"]} for e in top_level])
            fig = px.bar(tdf, x="name", y="duration_ms", title="Duration by step (ms)")
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("Raw trace JSON"):
            st.json(result.trace)

# --------------------------------------------------------------------- Settings tab
with tab_settings:
    st.header("Settings & Environment")
    st.subheader("LLM configuration")
    st.write(f"**Configured provider (.env):** `{settings.llm_provider}`")
    st.write(f"**Effective provider (after key check):** `{settings.effective_llm_provider}`")
    st.write(f"**OpenAI key set:** {'✅' if settings.openai_api_key else '❌'}")
    st.write(f"**Anthropic key set:** {'✅' if settings.anthropic_api_key else '❌'}")

    st.subheader("Retrieval configuration")
    st.json({
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k_retrieval": settings.top_k_retrieval,
        "top_k_rerank": settings.top_k_rerank,
        "hybrid_alpha (bm25 weight)": settings.hybrid_alpha,
    })

    st.subheader("Registered tools")
    tools = st.session_state.orchestrator.tool_registry.list_tools()
    st.dataframe(pd.DataFrame(tools), use_container_width=True, hide_index=True)

    st.subheader("Conversation memory")
    st.write(f"Turns stored: {len(st.session_state.memory.turns)}")
    if st.session_state.memory.turns:
        st.dataframe(pd.DataFrame(st.session_state.memory.to_records()), use_container_width=True, hide_index=True)
