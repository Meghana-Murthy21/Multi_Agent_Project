import os
from langchain_ollama import ChatOllama
from services.pdf_service import search_similar_chunks
from services.chat_service import save_agent_log
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3")

# Minimum similarity to even attempt answering
CONFIDENCE_THRESHOLD = 0.35

llm = ChatOllama(
    model=OLLAMA_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0,        # 0 = no creativity = less hallucination
)

# ─────────────────────────────────────────────
# STRICT PROMPT — NO HALLUCINATION
# ─────────────────────────────────────────────

STRICT_SYSTEM_PROMPT = """You are a document assistant. 
You ONLY answer questions using the document excerpts provided below.

STRICT RULES — you must follow all of these:
1. ONLY use information from the provided document excerpts.
2. If the answer is not in the excerpts, say exactly: 
   "I could not find this information in the provided documents."
3. NEVER use your own knowledge or make anything up.
4. NEVER guess or assume anything not written in the excerpts.
5. Always mention which document and page number your answer comes from.
6. If only partial information is found, say it is partial and what is missing.
7. Do not add any extra explanation beyond what is in the documents.

Document excerpts are provided below. Use ONLY these.
"""


def build_context(chunks: list) -> str:
    """
    Builds a clear context string from retrieved chunks.
    Each chunk is labeled with document name and page number.
    """
    if not chunks:
        return ""

    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"[Excerpt {i+1} | Document: {chunk['doc_name']} | Page: {chunk['page_number']}]\n"
            f"{chunk['chunk_text']}"
        )
    return "\n\n---\n\n".join(context_parts)


def format_sources(chunks: list) -> str:
    """
    Formats sources for display in the UI.
    Example: Annual_Report.pdf (Page 4), Policy.pdf (Page 12)
    """
    seen = set()
    sources = []
    for chunk in chunks:
        key = f"{chunk['doc_name']} (Page {chunk['page_number']})"
        if key not in seen:
            seen.add(key)
            sources.append(key)
    return ", ".join(sources)


def retrieve_and_answer(
    query: str,
    session_id: str,
    history: list = None,
    doc_filter: list = None
) -> dict:
    """
    RAG pipeline with strict anti-hallucination:
    1. Search for relevant chunks
    2. Check quality — if too low, refuse to answer
    3. Build context from chunks
    4. Ask LLM strictly using only that context
    5. Return answer with sources
    """

    # ── Step 1: Search with retry and quality check ──────────────────────
    search_result = search_similar_chunks(
        query=query,
        top_k=5,
        doc_filter=doc_filter
    )

    chunks   = search_result["results"]
    quality  = search_result["quality"]
    attempts = search_result["attempts"]

    save_agent_log(
        session_id=session_id,
        agent_name="retrieval_agent",
        decision=f"Search quality: {quality['quality']}",
        details=(
            f"Query: {query} | "
            f"Attempts: {attempts} | "
            f"Chunks found: {len(chunks)} | "
            f"Avg similarity: {quality.get('avg_similarity', 0)}"
        )
    )

    # ── Step 2: Confidence check — refuse if quality too low ─────────────
    if not chunks:
        save_agent_log(
            session_id=session_id,
            agent_name="retrieval_agent",
            decision="Refused to answer — no chunks found",
            details="No relevant content found in any document"
        )
        return {
            "answer": "I could not find this information in the provided documents.",
            "sources": [],
            "quality": quality,
            "refused": True
        }

    best_similarity = quality.get("best_similarity", 0)
    if best_similarity < CONFIDENCE_THRESHOLD:
        save_agent_log(
            session_id=session_id,
            agent_name="retrieval_agent",
            decision=f"Refused to answer — low confidence ({best_similarity})",
            details=f"Best similarity {best_similarity} is below threshold {CONFIDENCE_THRESHOLD}"
        )
        return {
            "answer": (
                f"I found some content in the documents but I am not confident "
                f"it answers your question (confidence: {best_similarity}). "
                f"Please rephrase your question or check if the topic is covered in the uploaded documents."
            ),
            "sources": [],
            "quality": quality,
            "refused": True
        }

    # ── Step 3: Build context from chunks ────────────────────────────────
    context = build_context(chunks)
    sources = format_sources(chunks)

    # ── Step 4: Build messages with strict prompt ─────────────────────────
    messages = [{"role": "system", "content": STRICT_SYSTEM_PROMPT}]

    # Add last 3 turns of history for context
    if history:
        for msg in history[-6:]:
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })

    # Final user message with context
    messages.append({
        "role": "user",
        "content": (
            f"Document excerpts:\n\n{context}\n\n"
            f"---\n\n"
            f"Question: {query}\n\n"
            f"Remember: Answer ONLY from the document excerpts above."
        )
    })

    # ── Step 5: Get answer from LLM ──────────────────────────────────────
    try:
        response = llm.invoke(messages)
        answer   = response.content

        save_agent_log(
            session_id=session_id,
            agent_name="retrieval_agent",
            decision="Answer generated successfully",
            details=f"Sources used: {sources}"
        )

        return {
            "answer": answer,
            "sources": [
                {
                    "doc": c["doc_name"],
                    "page": c["page_number"],
                    "similarity": c["similarity"],
                    "excerpt": c["chunk_text"][:150] + "..."
                }
                for c in chunks
            ],
            "quality": quality,
            "refused": False
        }

    except Exception as e:
        save_agent_log(
            session_id=session_id,
            agent_name="retrieval_agent",
            decision="Error during LLM call",
            details=str(e)
        )
        return {
            "answer": "An error occurred while generating the answer. Please try again.",
            "sources": [],
            "quality": quality,
            "refused": True
        }