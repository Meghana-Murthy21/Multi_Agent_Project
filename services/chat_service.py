import os
import uuid
from db.db_setup import get_connection
from dotenv import load_dotenv

load_dotenv()


# ─────────────────────────────────────────────
# SESSION MANAGEMENT
# ─────────────────────────────────────────────

def create_session(mode: str = "auto") -> str:
    """Creates a new chat session and returns session_id."""
    session_id = str(uuid.uuid4())
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("""
            INSERT INTO chat_sessions (session_id, mode)
            VALUES (%s, %s)
        """, (session_id, mode))
        conn.commit()
        return session_id
    finally:
        cur.close()
        conn.close()


def get_or_create_session(session_id: str = None, mode: str = "auto") -> str:
    """Returns existing session or creates new one."""
    if session_id:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT session_id FROM chat_sessions WHERE session_id = %s",
            (session_id,)
        )
        result = cur.fetchone()
        cur.close()
        conn.close()
        if result:
            return session_id
    return create_session(mode)


# ─────────────────────────────────────────────
# SAVE AND LOAD MESSAGES
# ─────────────────────────────────────────────

def save_message(
    session_id: str,
    role: str,
    content: str,
    agent_used: str = None,
    sources: str = None
):
    """Saves a single message to the database."""
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("""
            INSERT INTO chat_messages
                (session_id, role, content, agent_used, sources)
            VALUES (%s, %s, %s, %s, %s)
        """, (session_id, role, content, agent_used, sources))
        conn.commit()
    finally:
        cur.close()
        conn.close()


def get_history(session_id: str, limit: int = 10) -> list:
    """Returns last N messages for a session."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT role, content, agent_used, sources, created_at
        FROM chat_messages
        WHERE session_id = %s
        ORDER BY created_at DESC
        LIMIT %s
    """, (session_id, limit))
    rows = cur.fetchall()
    cur.close()
    conn.close()

    # Reverse so oldest message is first
    messages = [
        {
            "role": r[0],
            "content": r[1],
            "agent_used": r[2],
            "sources": r[3],
            "created_at": str(r[4])
        }
        for r in reversed(rows)
    ]
    return messages


def format_history_for_llm(messages: list) -> list:
    """
    Converts DB messages into LangChain format.
    Only keeps role and content.
    """
    return [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m["role"] in ("user", "assistant")
    ]


def get_all_sessions() -> list:
    """Returns all chat sessions."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT s.session_id, s.mode, s.created_at,
               COUNT(m.id) as message_count
        FROM chat_sessions s
        LEFT JOIN chat_messages m ON s.session_id = m.session_id
        GROUP BY s.session_id
        ORDER BY s.created_at DESC
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return [
        {
            "session_id": r[0],
            "mode": r[1],
            "created_at": str(r[2]),
            "message_count": r[3]
        }
        for r in rows
    ]


def delete_session(session_id: str) -> bool:
    """Deletes a session and all its messages."""
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "DELETE FROM chat_sessions WHERE session_id = %s RETURNING session_id",
            (session_id,)
        )
        result = cur.fetchone()
        conn.commit()
        return result is not None
    finally:
        cur.close()
        conn.close()


# ─────────────────────────────────────────────
# AGENT LOGS
# ─────────────────────────────────────────────

def save_agent_log(
    session_id: str,
    agent_name: str,
    decision: str,
    details: str = None
):
    """Saves what each agent decided — for logs and debugging."""
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("""
            INSERT INTO agent_logs
                (session_id, agent_name, decision, details)
            VALUES (%s, %s, %s, %s)
        """, (session_id, agent_name, decision, details))
        conn.commit()
    finally:
        cur.close()
        conn.close()


def get_agent_logs(session_id: str) -> list:
    """Returns all agent decisions for a session."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT agent_name, decision, details, created_at
        FROM agent_logs
        WHERE session_id = %s
        ORDER BY created_at ASC
    """, (session_id,))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return [
        {
            "agent": r[0],
            "decision": r[1],
            "details": r[2],
            "created_at": str(r[3])
        }
        for r in rows
    ]