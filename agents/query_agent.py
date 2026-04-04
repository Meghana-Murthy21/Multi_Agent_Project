import os
from langchain_ollama import ChatOllama
from services.chat_service import save_agent_log
from services.pdf_service import search_similar_chunks
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3.1")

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

    # Check PDF relevance by actually searching
    pdf_relevant = False
    if has_documents:
        try:
            search_result = search_similar_chunks(query, top_k=3)
            best_score = search_result["quality"].get("best_similarity", 0)
            if best_score >= 0.4:
                pdf_relevant = True
                print(f"📄 PDF similarity score: {best_score}")
        except Exception as e:
            print(f"PDF search error: {e}")
            pdf_relevant = False

    # Check DB relevance by matching query words against schema
    db_relevant = False
    if has_db_tables:
        try:
            from agents.sql_agent import get_schema
            schema = get_schema()
            if schema:
                query_words = query.lower().split()
                schema_lower = schema.lower()
                matches = sum(1 for word in query_words if word in schema_lower)
                if matches >= 1:
                    db_relevant = True
                    print(f"🗄️ DB schema matches: {matches}")
        except Exception as e:
            print(f"DB schema check error: {e}")
            db_relevant = False

    # Decide route based on actual content
    if pdf_relevant and db_relevant:
        return "BOTH"
    elif pdf_relevant:
        return "PDF"
    elif db_relevant:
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