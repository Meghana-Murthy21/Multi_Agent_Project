import psycopg2
from dotenv import load_dotenv
import os

load_dotenv()

DB_NAME     = os.getenv("DB_NAME")
DB_USER     = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST     = os.getenv("DB_HOST")
DB_PORT     = os.getenv("DB_PORT")


def get_connection():
    """Returns a connection to the database."""
    conn = psycopg2.connect(
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        host=DB_HOST,
        port=DB_PORT
    )
    return conn


def setup_database():
    """Creates all tables needed for the project."""
    conn = get_connection()
    cur = conn.cursor()

    # Enable pgvector extension
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    # Table to store PDF document info
    cur.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            id          SERIAL PRIMARY KEY,
            name        TEXT NOT NULL UNIQUE,
            page_count  INTEGER DEFAULT 0,
            created_at  TIMESTAMP DEFAULT NOW()
        );
    """)

    # Table to store PDF chunks and their embeddings
    cur.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            id          SERIAL PRIMARY KEY,
            document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
            doc_name    TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            chunk_text  TEXT NOT NULL,
            embedding   vector(768),
            created_at  TIMESTAMP DEFAULT NOW()
        );
    """)

    # Table to store chat sessions
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id          SERIAL PRIMARY KEY,
            session_id  TEXT NOT NULL UNIQUE,
            mode        TEXT DEFAULT 'auto',
            created_at  TIMESTAMP DEFAULT NOW()
        );
    """)

    # Table to store chat messages
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id          SERIAL PRIMARY KEY,
            session_id  TEXT NOT NULL,
            role        TEXT NOT NULL,
            content     TEXT NOT NULL,
            agent_used  TEXT,
            sources     TEXT,
            created_at  TIMESTAMP DEFAULT NOW()
        );
    """)

    # Table to store agent decision logs
    cur.execute("""
        CREATE TABLE IF NOT EXISTS agent_logs (
            id          SERIAL PRIMARY KEY,
            session_id  TEXT NOT NULL,
            agent_name  TEXT NOT NULL,
            decision    TEXT NOT NULL,
            details     TEXT,
            created_at  TIMESTAMP DEFAULT NOW()
        );
    """)

    conn.commit()
    cur.close()
    conn.close()
    print("✅ Database setup complete! All tables created.")


if __name__ == "__main__":
    setup_database()