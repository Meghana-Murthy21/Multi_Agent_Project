import streamlit as st
import pandas as pd
import os
import tempfile
from orchestrator import run
from services.pdf_service  import ingest_pdf, delete_document, list_documents
from services.chat_service import get_history, get_agent_logs
from db.db_setup import setup_database

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Multi-Agent AI System",
    page_icon  = "🤖",
    layout     = "wide"
)

# ── Initialize database on first run ─────────────────────────────────────────
setup_database()

# ── Session state ─────────────────────────────────────────────────────────────
if "session_id"   not in st.session_state:
    st.session_state.session_id   = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("🤖 Multi-Agent AI")
    st.markdown("---")

    # ── PDF Upload Section ────────────────────────────────────────────────
    st.subheader("📄 Upload PDF Files")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type    = ["pdf"],
        accept_multiple_files = True
    )

    if uploaded_files:
        if st.button("📥 Ingest PDFs", use_container_width=True):
            for uploaded_file in uploaded_files:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    # Save to temp file
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".pdf"
                    ) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name

                    result = ingest_pdf(tmp_path, uploaded_file.name)
                    os.unlink(tmp_path)

                    if result["status"] == "success":
                        st.success(
                            f"✅ {uploaded_file.name}\n"
                            f"{result['pages']} pages | {result['chunks']} chunks"
                        )
                    else:
                        st.error(f"❌ {uploaded_file.name}: {result['message']}")

    st.markdown("---")

    # ── Uploaded Documents List ───────────────────────────────────────────
    st.subheader("📚 Uploaded Documents")
    documents = list_documents()

    if documents:
        for doc in documents:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"📄 {doc['name']}")
                st.caption(f"{doc['page_count']} pages")
            with col2:
                if st.button("🗑️", key=f"del_{doc['name']}"):
                    if delete_document(doc["name"]):
                        st.success("Deleted!")
                        st.rerun()
    else:
        st.info("No documents uploaded yet.")

    st.markdown("---")

    # ── New Chat Button ───────────────────────────────────────────────────
    if st.button("🆕 New Chat", use_container_width=True):
        st.session_state.session_id   = None
        st.session_state.chat_history = []
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CHAT AREA
# ══════════════════════════════════════════════════════════════════════════════

st.title("🤖 Multi-Agent AI Assistant")
st.caption("Ask questions about your PDF documents or database.")
st.markdown("---")

# ── Display chat history ──────────────────────────────────────────────────────
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show sources if PDF answer
        if message.get("sources"):
            with st.expander("📄 Sources"):
                for source in message["sources"]:
                    st.write(
                        f"**{source['doc']}** — "
                        f"Page {source['page']} "
                        f"(similarity: {source['similarity']})"
                    )
                    st.caption(source.get("excerpt", ""))

        # Show SQL if DB answer
        if message.get("sql"):
            with st.expander("🔍 SQL Query Used"):
                st.code(message["sql"], language="sql")

        # Show table if data answer
        if message.get("rows") and message.get("format") in ("table", "chart"):
            with st.expander("📊 Data Table"):
                df = pd.DataFrame(message["rows"])
                st.dataframe(df, use_container_width=True)

        # Show chart if available
        if message.get("chart_path") and os.path.exists(message["chart_path"]):
            st.image(message["chart_path"])


# ── Chat input ────────────────────────────────────────────────────────────────
query = st.chat_input("Ask a question about your documents or data...")

if query:
    # Show user message
    with st.chat_message("user"):
        st.markdown(query)

    # Add to history
    st.session_state.chat_history.append({
        "role"   : "user",
        "content": query
    })

    # Run orchestrator
    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            result = run(
                query      = query,
                session_id = st.session_state.session_id
            )

        # Update session
        st.session_state.session_id = result["session_id"]

        # Show answer
        st.markdown(result["answer"])

        # Show route info
        route_labels = {
            "PDF" : "📄 Answered from Documents",
            "DB"  : "🗄️ Answered from Database",
            "BOTH": "📄🗄️ Answered from Both Sources",
            "NONE": "❌ No sources available"
        }
        st.caption(route_labels.get(result["route"], ""))

        # Show sources
        if result.get("sources"):
            with st.expander("📄 Sources"):
                for source in result["sources"]:
                    st.write(
                        f"**{source['doc']}** — "
                        f"Page {source['page']} "
                        f"(similarity: {source['similarity']})"
                    )
                    st.caption(source.get("excerpt", ""))

        # Show SQL
        if result.get("sql"):
            with st.expander("🔍 SQL Query Used"):
                st.code(result["sql"], language="sql")

        # Show table
        if result.get("rows") and result.get("format") in ("table", "chart"):
            with st.expander("📊 Data Table"):
                df = pd.DataFrame(result["rows"])
                st.dataframe(df, use_container_width=True)

        # Show chart
        if result.get("chart_path") and os.path.exists(result["chart_path"]):
            st.image(result["chart_path"])

        # Show agent logs
        if st.session_state.session_id:
            logs = get_agent_logs(st.session_state.session_id)
            if logs:
                with st.expander("🧠 Agent Decision Logs"):
                    for log in logs:
                        st.write(
                            f"**{log['agent']}** → {log['decision']}"
                        )
                        if log["details"]:
                            st.caption(log["details"])

    # Save to session chat history
    st.session_state.chat_history.append({
        "role"      : "assistant",
        "content"   : result["answer"],
        "sources"   : result.get("sources", []),
        "sql"       : result.get("sql"),
        "rows"      : result.get("rows", []),
        "format"    : result.get("format", "text"),
        "chart_path": result.get("chart_path")
    })