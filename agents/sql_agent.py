import os
import re
from langchain_ollama import ChatOllama
from db.db_setup import get_connection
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

# ─────────────────────────────────────────────
# GET DATABASE SCHEMA
# ─────────────────────────────────────────────

def get_schema() -> str:
    """
    Reads all user tables and columns from PostgreSQL.
    This is given to the LLM so it knows what tables exist.
    Excludes system tables used by our app.
    """
    conn = get_connection()
    cur  = conn.cursor()

    cur.execute("""
        SELECT
            t.table_name,
            c.column_name,
            c.data_type
        FROM information_schema.tables t
        JOIN information_schema.columns c
            ON t.table_name = c.table_name
            AND t.table_schema = c.table_schema
        WHERE t.table_schema = 'public'
          AND t.table_name NOT IN (
              'documents', 'embeddings',
              'chat_sessions', 'chat_messages', 'agent_logs'
          )
        ORDER BY t.table_name, c.ordinal_position
    """)

    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        return "No user tables found in the database."

    schema_lines = []
    current_table = None
    for row in rows:
        table, column, dtype = row
        if table != current_table:
            current_table = table
            schema_lines.append(f"\nTable: {table}")
        schema_lines.append(f"  - {column} ({dtype})")

    return "\n".join(schema_lines)


# ─────────────────────────────────────────────
# SAFETY CHECK
# ─────────────────────────────────────────────

def is_safe_sql(sql: str) -> bool:
    """
    Only allows SELECT queries.
    Blocks any query that could modify or delete data.
    """
    sql_clean = sql.strip().upper()

    # Must start with SELECT or WITH (for CTEs)
    if not (sql_clean.startswith("SELECT") or sql_clean.startswith("WITH")):
        return False

    # Block dangerous keywords
    dangerous = [
        "INSERT", "UPDATE", "DELETE", "DROP",
        "TRUNCATE", "ALTER", "CREATE", "GRANT",
        "REVOKE", "EXECUTE", "EXEC"
    ]
    for keyword in dangerous:
        if re.search(r'\b' + keyword + r'\b', sql_clean):
            return False

    return True


# ─────────────────────────────────────────────
# SQL GENERATION
# ─────────────────────────────────────────────

SQL_PROMPT = """You are a PostgreSQL expert.
Your job is to convert a user question into a safe SQL SELECT query.

STRICT RULES:
1. Only write SELECT statements. Never INSERT, UPDATE, DELETE, DROP or any other command.
2. Use only the tables and columns shown in the schema below.
3. Always add LIMIT 100 unless user asks for all records or aggregations.
4. Write clean and correct PostgreSQL syntax.
5. Return ONLY the SQL query — no explanation, no markdown, no backticks.
6. If the question cannot be answered from the schema, return exactly:
   CANNOT_ANSWER

Database schema:
{schema}
"""

def generate_sql(query: str, schema: str, history: list = None) -> str:
    """
    Converts natural language question to SQL query.
    Returns SQL string or 'CANNOT_ANSWER'.
    """
    messages = [{
        "role": "system",
        "content": SQL_PROMPT.format(schema=schema)
    }]

    # Add last 3 conversation turns for context
    if history:
        for msg in history[-6:]:
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })

    messages.append({
        "role": "user",
        "content": f"Question: {query}"
    })

    response = llm.invoke(messages)
    sql      = response.content.strip()

    # Clean up any markdown the LLM might add
    sql = sql.replace("```sql", "").replace("```", "").strip()

    return sql


# ─────────────────────────────────────────────
# SQL EXECUTION
# ─────────────────────────────────────────────

def execute_sql(sql: str) -> dict:
    """
    Executes a SQL query and returns rows as list of dicts.
    """
    conn = get_connection()
    cur  = conn.cursor()

    try:
        cur.execute(sql)
        columns = [desc[0] for desc in cur.description]
        rows    = cur.fetchall()
        data    = [dict(zip(columns, row)) for row in rows]

        return {
            "status"  : "success",
            "columns" : columns,
            "rows"    : data,
            "count"   : len(data)
        }

    except Exception as e:
        return {
            "status" : "error",
            "message": str(e),
            "columns": [],
            "rows"   : [],
            "count"  : 0
        }

    finally:
        cur.close()
        conn.close()


# ─────────────────────────────────────────────
# ANSWER SYNTHESIS
# ─────────────────────────────────────────────

SYNTHESIS_PROMPT = """You are a data analyst assistant.
Given a SQL query result, explain it clearly in plain English.

RULES:
1. Summarize the key findings in 2-3 sentences.
2. Highlight important numbers, trends or patterns.
3. If result is empty, say no data was found.
4. Be concise — do not repeat every row.
5. Do not make up anything beyond what the data shows.
"""

def synthesize_answer(query: str, sql: str, rows: list) -> str:
    """
    Asks LLM to explain the SQL results in plain English.
    """
    if not rows:
        return "The query returned no results."

    # Show max 20 rows to LLM to avoid token overload
    sample     = rows[:20]
    sample_str = "\n".join(str(row) for row in sample)
    total      = len(rows)

    prompt = (
        f"User question: {query}\n\n"
        f"SQL query used: {sql}\n\n"
        f"Results ({total} rows total, showing first {len(sample)}):\n"
        f"{sample_str}\n\n"
        f"Please explain these results in plain English."
    )

    response = llm.invoke([
        {"role": "system", "content": SYNTHESIS_PROMPT},
        {"role": "user",   "content": prompt}
    ])

    return response.content


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def query_database(
    query     : str,
    session_id: str,
    history   : list = None
) -> dict:
    """
    Full SQL agent pipeline:
    1. Get database schema
    2. Generate SQL from natural language
    3. Safety check the SQL
    4. Execute SQL
    5. Synthesize plain English answer
    6. Return everything

    Returns:
    {
        answer   : plain English summary,
        sql      : the SQL query used,
        rows     : list of result rows,
        columns  : list of column names,
        count    : number of rows,
        status   : success or error
    }
    """

    # ── Step 1: Get schema ───────────────────────────────────────────────
    schema = get_schema()

    if schema == "No user tables found in the database.":
        save_agent_log(
            session_id = session_id,
            agent_name = "sql_agent",
            decision   = "No user tables found",
            details    = "Database has no queryable tables"
        )
        return {
            "answer" : "No database tables found to query. Please make sure your data is loaded into the database.",
            "sql"    : None,
            "rows"   : [],
            "columns": [],
            "count"  : 0,
            "status" : "error"
        }

    # ── Step 2: Generate SQL ─────────────────────────────────────────────
    print(f"🔄 Generating SQL for: {query}")
    sql = generate_sql(query, schema, history)
    print(f"📝 Generated SQL: {sql}")

    save_agent_log(
        session_id = session_id,
        agent_name = "sql_agent",
        decision   = "SQL generated",
        details    = f"Query: {query} | SQL: {sql}"
    )

    # ── Step 3: Handle CANNOT_ANSWER ────────────────────────────────────
    if "CANNOT_ANSWER" in sql.upper():
        save_agent_log(
            session_id = session_id,
            agent_name = "sql_agent",
            decision   = "Cannot answer from schema",
            details    = f"Query: {query}"
        )
        return {
            "answer" : "I could not find relevant tables or columns in the database to answer your question.",
            "sql"    : None,
            "rows"   : [],
            "columns": [],
            "count"  : 0,
            "status" : "cannot_answer"
        }

    # ── Step 4: Safety check ─────────────────────────────────────────────
    if not is_safe_sql(sql):
        save_agent_log(
            session_id = session_id,
            agent_name = "sql_agent",
            decision   = "Unsafe SQL blocked",
            details    = f"SQL: {sql}"
        )
        return {
            "answer" : "I generated an unsafe query and blocked it for security. Only SELECT queries are allowed.",
            "sql"    : sql,
            "rows"   : [],
            "columns": [],
            "count"  : 0,
            "status" : "blocked"
        }

    # ── Step 5: Execute SQL ──────────────────────────────────────────────
    print(f"⚙️  Executing SQL...")
    result = execute_sql(sql)

    if result["status"] == "error":
        save_agent_log(
            session_id = session_id,
            agent_name = "sql_agent",
            decision   = "SQL execution failed",
            details    = result["message"]
        )
        return {
            "answer" : f"SQL execution error: {result['message']}",
            "sql"    : sql,
            "rows"   : [],
            "columns": [],
            "count"  : 0,
            "status" : "error"
        }

    # ── Step 6: Synthesize answer ────────────────────────────────────────
    print(f"✅ SQL returned {result['count']} rows. Synthesizing answer...")
    answer = synthesize_answer(query, sql, result["rows"])

    save_agent_log(
        session_id = session_id,
        agent_name = "sql_agent",
        decision   = "Answer synthesized successfully",
        details    = f"Rows returned: {result['count']}"
    )

    return {
        "answer" : answer,
        "sql"    : sql,
        "rows"   : result["rows"],
        "columns": result["columns"],
        "count"  : result["count"],
        "status" : "success"
    }