import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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


def decide_format(rows: list, needs_chart: bool) -> str:
    if not rows:
        return "text"
    if needs_chart and len(rows) > 1:
        return "chart"
    if len(rows) == 1 and len(rows[0]) <= 3:
        return "text"
    return "table"


def generate_chart(rows: list, columns: list, query: str) -> str:
    """
    Generates a chart from data and saves it.
    Returns the file path of saved chart.
    """
    try:
        df  = pd.DataFrame(rows)
        fig, ax = plt.subplots(figsize=(10, 5))

        # Pick chart type based on data
        if len(columns) == 2:
            col_x = columns[0]
            col_y = columns[1]

            # Check if y column is numeric
            if pd.api.types.is_numeric_dtype(df[col_y]):
                sns.barplot(data=df, x=col_x, y=col_y, ax=ax, palette="Blues_d")
                ax.set_title(query[:60])
                ax.set_xlabel(col_x)
                ax.set_ylabel(col_y)
                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()
            else:
                # Count plot
                df[col_x].value_counts().plot(kind="bar", ax=ax, color="steelblue")
                ax.set_title(query[:60])
                plt.tight_layout()

        elif len(columns) >= 3:
            col_x = columns[0]
            col_y = columns[1]
            if pd.api.types.is_numeric_dtype(df[col_y]):
                sns.lineplot(data=df, x=col_x, y=col_y, ax=ax, marker="o")
                ax.set_title(query[:60])
                plt.xticks(rotation=45, ha="right")
                plt.tight_layout()

        chart_path = "chart_output.png"
        plt.savefig(chart_path)
        plt.close()
        return chart_path

    except Exception as e:
        print(f"Chart generation error: {e}")
        return None


def analyze(
    query      : str,
    rows       : list,
    columns    : list,
    needs_chart: bool,
    session_id : str
) -> dict:
    """
    Analysis agent:
    1. Decides format — text, table or chart
    2. Generates chart if needed
    3. Logs decision
    """
    fmt = decide_format(rows, needs_chart)

    chart_path = None
    if fmt == "chart":
        chart_path = generate_chart(rows, columns, query)
        if not chart_path:
            fmt = "table"

    save_agent_log(
        session_id = session_id,
        agent_name = "analysis_agent",
        decision   = f"Format decided: {fmt}",
        details    = f"Rows: {len(rows)} | Needs chart: {needs_chart}"
    )

    return {
        "format"    : fmt,
        "chart_path": chart_path,
        "rows"      : rows,
        "columns"   : columns
    }