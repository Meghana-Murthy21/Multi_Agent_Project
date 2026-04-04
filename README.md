# Multi-Agent AI System

A multi-agent AI system built using Streamlit, LangChain, Ollama and PostgreSQL that can answer questions from uploaded PDF documents and a PostgreSQL database. 
---

## What This Project Does

1. RAG Application Development
Read and process single or multiple PDF files
Create and store embeddings in PostgreSQL for the uploaded files
Provide functionality to add or delete embeddings by selecting one or multiple files
Return answers along with the source (PDF name and page number)
Store chat history in the same database
2. Database Chatbot Development
Accept natural language input from users
Query and retrieve data from a PostgreSQL database
Generate responses in plain text, tabular format, and relevant charts/plots for deeper analysis
Maintain chat history to support contextual follow-up questions
3. Multi-Agent System Implementation (Core Orchestration)
Implement a multi-agent architecture to handle the above use case:
User Query Agent: Understands and routes the user query
Document Retrieval Agent: Handles RAG-based retrieval from PDFs
SQL/Database Agent: Converts natural language to SQL and queries PostgreSQL
Analysis Agent: Decides whether to return text, table, or chart
Response Agent: Combines outputs and generates the final response

This project takes a user question and intelligently decides whether to search uploaded PDF files, query a database, or both. It then returns the answer in the best format — plain text, table, or chart.

---

## Project Structure

```
multi_agent_project/
├── .env                    
├── requirements.txt        
├── orchestrator.py         
├── app.py                  
├── db/
│   └── db_setup.py         
├── services/
│   ├── pdf_service.py      
│   └── chat_service.py     
└── agents/
    ├── query_agent.py      
    ├── retrieval_agent.py  
    ├── sql_agent.py        
    ├── analysis_agent.py   
    └── response_agent.py   
```

---

## Requirements

- Python 3.10+. I have used 3.11
- PostgreSQL with pgvector extension
- Ollama installed locally

---

## Installation

**Step 1 - Create virtual environment**

```bash
python -m venv myenv
myenv\Scripts\activate
```

**Step 2 - Install packages**

```bash
pip install -r requirements.txt
```

**Step 3 - Pull Ollama models**

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

**Step 4 - Create .env file**

```
DB_NAME=multiagent_db
DB_USER=postgres
DB_PASSWORD=your_password
DB_HOST=localhost
DB_PORT=5432
OLLAMA_MODEL=llama3.1
OLLAMA_BASE_URL=http://localhost:11434
```

**Step 5 - Create database in PostgreSQL**

```sql
CREATE DATABASE multiagent_db;
```

**Step 6 - Setup database tables**

```bash
python db/db_setup.py
```

**Step 7 - Run the app**

```bash
streamlit run app.py
```

---

## How It Works

When a user types a question the system follows this flow:

**Step 1 - Query Agent routes the question**

The query agent first does a semantic search on the uploaded PDF embeddings and checks the similarity score. It also checks if the query words match any table or column names in the database schema. Based on this:
- If PDF similarity score is above 0.4 then routes to PDF
- If query words match database schema then routes to DB
- If both conditions are true then routes to BOTH
- If neither matches then defaults to PDF

**Step 2 - Retrieval Agent handles PDF questions**

Uses RAG which stands for Retrieval Augmented Generation. The user question is converted to a 768 dimension vector using nomic-embed-text embedding model. This vector is compared against all stored PDF chunk vectors in PostgreSQL using cosine similarity search through pgvector. Top 5 most similar chunks are retrieved. A confidence threshold of 0.35 is applied meaning if the best similarity score is below this value the system refuses to answer instead of guessing. If the quality is acceptable the chunks are passed to llama3.1 with a strict prompt that only allows answering from those chunks. The answer always includes the source PDF name and page number.

**Step 3 - SQL Agent handles database questions**

The database schema is read and passed to llama3.1 along with the user question. The model generates a SQL SELECT query. A safety check is applied that blocks any query that is not a SELECT statement to protect the data from being modified. The query runs on the database and results come back. These results are then sent to llama3.1 again to explain in plain English.

**Step 4 - Analysis Agent decides the format**

Looks at the returned data and decides the best way to show it:
- Single value result then plain text
- Multiple rows then table
- User asked for chart and data is numeric then chart
- Chart type is picked by keywords in the question — pie or distribution gives pie chart, trend or monthly gives line chart, everything else gives bar chart

**Step 5 - Response Agent builds the final answer**

- PDF only then returns RAG answer with source file name and page number
- DB only then returns SQL answer with table or chart
- BOTH then merges both answers into one combined response using llama3.1

**Step 6 - Everything is saved**

Every question and answer is saved to chat_history table in PostgreSQL. Every agent decision is saved to agent_logs table so the full decision trail can be traced at any time.

---

## Embedding and Retrieval Details

| Item | Detail |
|---|---|
| Embedding model | nomic-embed-text via Ollama |
| Vector dimensions | 768 |
| Vector storage | pgvector in PostgreSQL |
| Similarity measure | Cosine similarity |
| Routing threshold | 0.4 for routing decision |
| Confidence threshold | 0.35 minimum to answer |
| Chunk size | 512 characters |
| Chunk overlap | 50 characters |
| Chunks retrieved | Top 5 |

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Streamlit | Web interface |
| LangChain | AI framework |
| Ollama llama3 | Local LLM for answering |
| nomic-embed-text | Generating embeddings |
| PostgreSQL | Storing data and vectors |
| pgvector | Vector similarity search |
| pandas | Handling table data |
| matplotlib | Generating charts |

---

## Sample Questions

**PDF questions**
- I have used the document of my project of hate speech detection
- What is sentiment analysis?
- Explain the methodology used in the paper
- Summarize the document
- What are the key findings?

**Database questions**
- I have created a small dataset of employees
- Show all employees in IT department
- Who has the highest salary?
- Show average salary by department
- How many employees joined after 2021?
- Show a pie chart of employees by department
