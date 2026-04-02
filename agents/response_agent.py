import os
from langchain_ollama import ChatOllama
from services.chat_service import save_agent_log
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3")

llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)

MERGE_PROMPT = """You are a response synthesis agent.
You have received answers from two sources:
1. PDF documents
2. Database query

Combine them into one clear, well structured answer.
- Clearly mention which part came from documents and which from database.
- Remove any repetition.
- Be concise and helpful.
- Use simple language.
"""


def build_final_response(
    query        : str,
    route        : str,
    rag_result   : dict = None,
    sql_result   : dict = None,
    analysis     : dict = None,
    session_id   : str  = None
) -> dict:
    """
    Combines all agent outputs into final response.
    """

    # ── PDF only ─────────────────────────────────────────────────────────
    if route == "PDF" and rag_result:
        save_agent_log(
            session_id = session_id,
            agent_name = "response_agent",
            decision   = "Returning PDF answer",
            details    = f"Sources: {rag_result.get('sources', [])}"
        )
        return {
            "answer"    : rag_result.get("answer", ""),
            "sources"   : rag_result.get("sources", []),
            "sql"       : None,
            "format"    : "text",
            "chart_path": None,
            "rows"      : [],
            "columns"   : []
        }

    # ── DB only ───────────────────────────────────────────────────────────
    elif route == "DB" and sql_result and analysis:
        save_agent_log(
            session_id = session_id,
            agent_name = "response_agent",
            decision   = "Returning DB answer",
            details    = f"Format: {analysis.get('format')} | Rows: {len(analysis.get('rows', []))}"
        )
        return {
            "answer"    : sql_result.get("answer", ""),
            "sources"   : [],
            "sql"       : sql_result.get("sql"),
            "format"    : analysis.get("format", "table"),
            "chart_path": analysis.get("chart_path"),
            "rows"      : analysis.get("rows", []),
            "columns"   : analysis.get("columns", [])
        }

    # ── BOTH ──────────────────────────────────────────────────────────────
    elif route == "BOTH" and rag_result and sql_result:
        # Merge both answers
        merge_prompt = (
            f"Question: {query}\n\n"
            f"Document answer:\n{rag_result.get('answer', '')}\n\n"
            f"Database answer:\n{sql_result.get('answer', '')}"
        )
        response = llm.invoke([
            {"role": "system", "content": MERGE_PROMPT},
            {"role": "user",   "content": merge_prompt}
        ])
        merged_answer = response.content

        save_agent_log(
            session_id = session_id,
            agent_name = "response_agent",
            decision   = "Merged PDF and DB answers",
            details    = f"Route: BOTH"
        )
        return {
            "answer"    : merged_answer,
            "sources"   : rag_result.get("sources", []),
            "sql"       : sql_result.get("sql"),
            "format"    : analysis.get("format", "table") if analysis else "text",
            "chart_path": analysis.get("chart_path") if analysis else None,
            "rows"      : analysis.get("rows", []) if analysis else [],
            "columns"   : analysis.get("columns", []) if analysis else []
        }

    # ── Fallback ──────────────────────────────────────────────────────────
    else:
        return {
            "answer"    : "I could not find an answer. Please try rephrasing your question.",
            "sources"   : [],
            "sql"       : None,
            "format"    : "text",
            "chart_path": None,
            "rows"      : [],
            "columns"   : []
        }