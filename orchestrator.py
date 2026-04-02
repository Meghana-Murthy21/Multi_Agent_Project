import os
from services.pdf_service   import list_documents, search_similar_chunks
from services.chat_service  import (
    get_or_create_session, get_history,
    save_message, format_history_for_llm, save_agent_log
)
from agents.query_agent     import route_query
from agents.retrieval_agent import retrieve_and_answer
from agents.sql_agent       import query_database, get_schema
from agents.analysis_agent  import analyze
from agents.response_agent  import build_final_response


def run(
    query      : str,
    session_id : str  = None,
    doc_filter : list = None
) -> dict:
    """
    Main orchestrator — coordinates all 5 agents.

    Flow:
    User query
        → Query Agent    (decide PDF / DB / BOTH)
        → Retrieval Agent (if PDF)
        → SQL Agent       (if DB)
        → Analysis Agent  (format decision + chart)
        → Response Agent  (final answer)
    """

    # ── 1. Session ────────────────────────────────────────────────────────
    session_id = get_or_create_session(session_id)
    history_raw = get_history(session_id, limit=10)
    history     = format_history_for_llm(history_raw)

    # Save user message
    save_message(session_id, "user", query)

    # ── 2. Check available sources ────────────────────────────────────────
    documents     = list_documents()
    has_documents = len(documents) > 0

    schema        = get_schema()
    has_db_tables = schema != "No user tables found in the database."

    # ── 3. Route query ────────────────────────────────────────────────────
    routing = route_query(
        query         = query,
        session_id    = session_id,
        has_documents = has_documents,
        has_db_tables = has_db_tables
    )

    route       = routing["route"]
    needs_chart = routing["needs_chart"]

    # ── 4. Handle NONE case ───────────────────────────────────────────────
    if route == "NONE":
        answer = "No data sources found. Please upload PDF files or add data to the database."
        save_message(session_id, "assistant", answer, "orchestrator")
        return {
            "answer"    : answer,
            "session_id": session_id,
            "route"     : route,
            "sources"   : [],
            "sql"       : None,
            "format"    : "text",
            "chart_path": None,
            "rows"      : [],
            "columns"   : []
        }

    # ── 5. Run agents based on route ──────────────────────────────────────
    rag_result = None
    sql_result = None
    analysis   = None

    if route in ("PDF", "BOTH"):
        save_agent_log(session_id, "orchestrator", "Calling retrieval agent", f"Route: {route}")
        rag_result = retrieve_and_answer(
            query      = query,
            session_id = session_id,
            history    = history,
            doc_filter = doc_filter
        )

    if route in ("DB", "BOTH"):
        save_agent_log(session_id, "orchestrator", "Calling SQL agent", f"Route: {route}")
        sql_result = query_database(
            query      = query,
            session_id = session_id,
            history    = history
        )

        if sql_result and sql_result.get("rows"):
            analysis = analyze(
                query       = query,
                rows        = sql_result["rows"],
                columns     = sql_result["columns"],
                needs_chart = needs_chart,
                session_id  = session_id
            )

    # ── 6. Build final response ───────────────────────────────────────────
    save_agent_log(session_id, "orchestrator", "Calling response agent", f"Route: {route}")
    final = build_final_response(
        query      = query,
        route      = route,
        rag_result = rag_result,
        sql_result = sql_result,
        analysis   = analysis,
        session_id = session_id
    )

    # ── 7. Save assistant response ────────────────────────────────────────
    save_message(
        session_id = session_id,
        role       = "assistant",
        content    = final["answer"],
        agent_used = route,
        sources    = str(final.get("sources", []))
    )

    final["session_id"] = session_id
    final["route"]      = route
    return final