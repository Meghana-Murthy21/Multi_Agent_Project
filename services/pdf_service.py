import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGVector
from db.db_setup import get_connection
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

OLLAMA_BASE_URL      = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DB_NAME              = os.getenv("DB_NAME", "multiagent_db")
DB_USER              = os.getenv("DB_USER", "postgres")
DB_PASSWORD          = os.getenv("DB_PASSWORD", "#Megha")
DB_HOST              = os.getenv("DB_HOST", "localhost")
DB_PORT              = os.getenv("DB_PORT", "5432")
SIMILARITY_THRESHOLD = 0.3
MAX_RETRIES          = 2

CONNECTION_STRING = f"postgresql+psycopg://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"


@st.cache_resource
def get_vectorstore():
    embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url=OLLAMA_BASE_URL)
    return PGVector(
        embeddings=embeddings,
        collection_name="pdf_docs",
        connection=CONNECTION_STRING,
        use_jsonb=True,
    )


def ingest_pdf(file_path: str, doc_name: str) -> dict:
    try:
        loader = PyPDFLoader(file_path)
        pages  = loader.load()

        for page in pages:
            page.metadata["source"] = doc_name
            page.metadata["page"]   = page.metadata.get("page", 0) + 1

        splitter = RecursiveCharacterTextSplitter(
            chunk_size    = 512,
            chunk_overlap = 50,
            separators    = ["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_documents(pages)

        if not chunks:
            return {"status": "error", "message": "No text found in PDF"}

        get_vectorstore().add_documents(chunks)

        # Save document record
        conn = get_connection()
        cur  = conn.cursor()
        cur.execute("""
            INSERT INTO documents (name, page_count)
            VALUES (%s, %s)
            ON CONFLICT (name) DO UPDATE SET page_count = EXCLUDED.page_count
        """, (doc_name, len(pages)))
        conn.commit()
        cur.close()
        conn.close()

        return {
            "status"  : "success",
            "document": doc_name,
            "pages"   : len(pages),
            "chunks"  : len(chunks)
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}


def search_similar_chunks(query: str, top_k: int = 5, doc_filter: list = None) -> dict:
    vs      = get_vectorstore()
    results = vs.similarity_search_with_score(query, k=top_k)

    if not results:
        return {"results": [], "quality": {"quality": "bad"}, "attempts": 1}

    chunks = []
    for doc, score in results:
        similarity = round(1 - float(score), 3)
        src  = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")

        if doc_filter and src not in doc_filter:
            continue

        chunks.append({
            "doc_name"  : src,
            "page_number": page,
            "chunk_text": doc.page_content,
            "similarity": similarity
        })

    if not chunks:
        return {"results": [], "quality": {"quality": "bad"}, "attempts": 1}

    best = max(c["similarity"] for c in chunks)
    avg  = sum(c["similarity"] for c in chunks) / len(chunks)

    if best >= 0.5:
        quality = "good"
    elif best >= SIMILARITY_THRESHOLD:
        quality = "acceptable"
    else:
        quality = "low"

    valid = [c for c in chunks if c["similarity"] >= SIMILARITY_THRESHOLD]

    if not valid and chunks:
        # retry with expanded query
        expanded = "explain " + " ".join(query.split()[:4])
        results2 = vs.similarity_search_with_score(expanded, k=top_k)
        for doc, score in results2:
            similarity = round(1 - float(score), 3)
            if similarity >= SIMILARITY_THRESHOLD:
                valid.append({
                    "doc_name"   : doc.metadata.get("source", "unknown"),
                    "page_number": doc.metadata.get("page", "?"),
                    "chunk_text" : doc.page_content,
                    "similarity" : similarity
                })

    return {
        "results": valid if valid else chunks,
        "quality": {
            "quality"       : quality,
            "best_similarity": round(best, 3),
            "avg_similarity" : round(avg, 3)
        },
        "attempts": 1
    }


def list_documents() -> list:
    try:
        conn = get_connection()
        cur  = conn.cursor()
        cur.execute("""
            SELECT DISTINCT cmetadata->>'source' AS name
            FROM langchain_pg_embedding
            WHERE cmetadata->>'source' IS NOT NULL
            ORDER BY name
        """)
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return [{"name": r[0], "page_count": "?", "created_at": ""} for r in rows]
    except Exception:
        return []


def delete_document(doc_name: str) -> bool:
    try:
        conn = get_connection()
        cur  = conn.cursor()
        cur.execute(
            "DELETE FROM langchain_pg_embedding WHERE cmetadata->>'source' = %s",
            (doc_name,)
        )
        cur.execute(
            "DELETE FROM documents WHERE name = %s",
            (doc_name,)
        )
        conn.commit()
        cur.close()
        conn.close()
        get_vectorstore.clear()
        return True
    except Exception as e:
        print(f"Delete error: {e}")
        return False