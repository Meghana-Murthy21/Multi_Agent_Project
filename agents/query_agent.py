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

CHART_PROMPT = """You are a data visualization assistant.
Read the user question and decide if they want a chart or graph.
Reply with ONLY one word:
- YES if they want a chart, graph, plot, visualization or trend
- NO if they just want text or table answer
No explanation. Just YES or NO.
"""


def detect_route(query, has_documents=False, has_db_tables=False):

    if has_documents and not has_db_tables:
        return "PDF"
    if has_db_tables and not has_documents:
        return "DB"
    if not has_documents and not has_db_tables:
        return "NONE"

    question_lower = query.lower()

    db_keywords = [
        "show", "list", "count", "how many", "average", "total",
        "salary", "employee", "department", "top", "highest",
        "lowest", "maximum", "minimum", "sum", "filter", "record",
        "who has", "select", "data", "database", "table"
    ]

    pdf_keywords = [
        "what is", "explain", "define", "describe", "how does",
        "what are", "tell me about", "summarize", "according to",
        "document", "report", "paper", "policy", "chapter", "page",
        "meaning", "concept", "overview", "introduction"
    ]

    db_score  = sum(1 for k in db_keywords  if k in question_lower)
    pdf_score = sum(1 for k in pdf_keywords if k in question_lower)

    if pdf_score > db_score:
        return "PDF"
    elif db_score > pdf_score:
        return "DB"
    else:
        return "PDF"


def detect_chart_needed(query):
    response = llm.invoke([
        {"role": "system", "content": CHART_PROMPT},
        {"role": "user",   "content": f"Question: {query}"}
    ])
    return response.content.strip().upper() == "YES"


def route_query(query, session_id, has_documents=False, has_db_tables=False):

    print(f"🧭 Routing query: '{query}'")
    route = detect_route(query, has_documents, has_db_tables)
    print(f"📍 Route decided: {route}")

    needs_chart = False
    if route in ("DB", "BOTH"):
        needs_chart = detect_chart_needed(query)
        print(f"📊 Chart needed: {needs_chart}")

    save_agent_log(
        session_id = session_id,
        agent_name = "query_agent",
        decision   = f"Routed to: {route}",
        details    = (
            f"Query: {query} | "
            f"Has documents: {has_documents} | "
            f"Has DB tables: {has_db_tables} | "
            f"Needs chart: {needs_chart}"
        )
    )

    if route == "NONE":
        save_agent_log(
            session_id = session_id,
            agent_name = "query_agent",
            decision   = "No data sources available",
            details    = "Neither documents nor database tables found"
        )

    return {
        "route"      : route,
        "needs_chart": needs_chart,
        "query"      : query
    }