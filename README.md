# Text-To-SQL-AI

Ask questions about a SQLite database in plain English.  
The app uses a LangGraph workflow to understand the question, retrieve schema context, generate a read-only SQL query, run it, and show the result in a Streamlit UI.

This project is designed for:
- learning how text-to-SQL systems work end to end
- querying SQLite databases without writing SQL manually
- experimenting with schema retrieval plus LLM-based SQL generation

## What This App Can Do

- work with SQLite database files: `.db`, `.sqlite`, `.sqlite3`
- let you upload your own database from the Streamlit sidebar
- auto-build the schema index when needed
- auto-rebuild the schema index if the database file changes
- answer schema questions like table and column lookups
- block unsafe SQL and allow only read-only queries

## How It Works

The core workflow is:

1. `check_relevance`
   Decides whether the question is about the current database.
2. `retrieve_schema`
   Finds relevant schema context from the indexed database structure.
3. `generate_sql`
   Produces a read-only SQLite query.
4. `execute_and_validate`
   Runs the SQL and retries if generation fails.
5. `format_response`
   Converts the raw SQL result into a natural-language answer.

## Tech Stack

| Layer | Tool |
|-------|------|
| UI | Streamlit |
| Agent workflow | LangGraph |
| LLM interface | LangChain |
| LLM providers | Groq or Ollama |
| Database | SQLite + SQLAlchemy |
| Retrieval store | ChromaDB |
| Embeddings | sentence-transformers |

## Project Structure

```text
.
├── app.py
├── agent/
│   ├── graph.py
│   ├── memory.py
│   ├── nodes.py
│   ├── observability.py
│   └── state.py
├── database/
│   └── db_utils.py
├── eval/
│   ├── benchmark.py
│   ├── metrics.py
│   └── questions.json
├── rag/
│   ├── embeddings.py
│   ├── index_utils.py
│   ├── retriever.py
│   └── schema_indexer.py
├── scripts/
│   └── inspect_db.py
├── .env.example
├── requirements.txt
└── README.md
```

## Before You Start

You need:

- `git`
- `Python`
- internet access for package installation
- one LLM backend:
  - `Groq` API key, or
  - `Ollama` running locally

Recommended:
- use a virtual environment
- use PowerShell on Windows

## Beginner Setup Guide

These steps are written so someone can clone the repo and run it from scratch.

### 1. Clone the repository

```powershell
git clone https://github.com/Shreyash-Gaur/Text-To-SQL-AI.git
cd Text-To-SQL-AI
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

After activation, your prompt should show something like `(.venv)`.

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4. Install the dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Create your environment file

```powershell
Copy-Item .env.example .env
```

### 6. Choose an LLM backend

You must configure one of these options.

#### Option A: Groq (recommended for easiest setup)

Open `.env` and replace:

```env
GROQ_API_KEY=your_groq_key_here
```

with your real Groq API key.

Leave `OLLAMA_MODEL` commented out if you use Groq.

#### Option B: Ollama (run locally)

Install Ollama first, then pull a model:

```powershell
ollama pull llama3
```

Make sure Ollama is running, then set this in `.env`:

```env
# GROQ_API_KEY=your_groq_key_here
OLLAMA_MODEL=llama3
```

### 7. Run the app

Use this exact command:

```powershell
python -m streamlit run app.py
```

Then open the browser URL shown in the terminal, usually:

```text
http://localhost:8501
```

## First Run: What to Expect

When the app opens:

- the default database is `database/chinook.db`
- if that file is missing, the app can download it automatically when you click `Use DB`
- when you click `Use DB`, the app checks whether a schema index exists
- if no index exists, it builds one automatically
- if the database file changed, it rebuilds the index automatically

You do not need to manually build the schema index for normal use.

## How to Use the App

### Use the default sample database

1. Start the app.
2. In the sidebar, leave the default Chinook database selected.
3. Click `Use DB`.
4. Ask a question like:
   - `Who are the top 5 customers by total spend?`
   - `List all genres`
   - `How many invoices were issued in 2010?`

### Upload your own SQLite database

1. In the sidebar, click `Upload SQLite DB`.
2. Upload a file ending in `.db`, `.sqlite`, or `.sqlite3`.
3. Select that uploaded database from the dropdown.
4. Click `Use DB`.
5. Wait for indexing if needed.
6. Ask questions in plain English.

Examples:
- `List all products`
- `What are the columns in orders?`
- `Show the top 10 customers by revenue`
- `How many rows are in this table?`

## Environment File Reference

`.env.example`

```env
# Use one of these backends
GROQ_API_KEY=your_groq_key_here
# OLLAMA_MODEL=llama3

# Optional: path to your SQLite database file
# DB_PATH=database/chinook.db
```

Notes:
- set `GROQ_API_KEY` if you want to use Groq
- set `OLLAMA_MODEL` if you want to use Ollama
- `DB_PATH` is optional because you can choose databases from the UI

## Manual Schema Index Build

This is optional.  
You usually do not need this because the app handles it automatically when you click `Use DB`.

If you still want to build the schema index manually:

```powershell
python rag/schema_indexer.py
```

## Evaluation

The benchmark uses the current/default database and the predefined questions in `eval/questions.json`.

Run it with:

```powershell
python eval/benchmark.py
```

Important:
- the benchmark questions are Chinook-specific
- you still need a working LLM backend for evaluation
- execution accuracy is usually more meaningful than exact SQL string match

## Useful Commands

Inspect a SQLite database schema from the terminal:

```powershell
python scripts/inspect_db.py database\your_file.db
```

Run the app:

```powershell
python -m streamlit run app.py
```

## Troubleshooting

### `streamlit : The term 'streamlit' is not recognized`

Use:

```powershell
python -m streamlit run app.py
```

and make sure your virtual environment is activated.

### `No module named streamlit`

You are using the wrong Python environment. Activate `.venv` first:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

### The app opens, but answers say the LLM backend is unavailable

Check one of these:

- your `GROQ_API_KEY` is set correctly in `.env`
- or Ollama is installed, running, and the model exists

### The app answers schema questions but not normal data questions

That usually means:

- the LLM backend is not available
- or the question is too vague for the current schema

Try more specific prompts like:

- `List all products`
- `Show top 5 customers by spending`
- `What are the columns in orders?`

### The database changed but answers still look outdated

Just click `Use DB` again.  
If the file changed, the app should rebuild the schema index automatically.  
There is also an `Advanced` section in the sidebar with `Force rebuild index`.

## Local Files Created at Runtime

These are generated locally:

- `database/chinook.db`
- `chroma_db/`
- `logs/agent.log`

They should not be committed.

## Notes and Limitations

- this app is for `SQLite` databases only
- only read-only SQL queries are allowed
- answer quality depends on the LLM backend
- very unusual schemas or vague wording may still produce imperfect results

## Requirements

The current direct dependencies are pinned in `requirements.txt`:

```text
chromadb==1.5.9
langchain-core==1.3.3
langchain-groq==1.1.2
langchain-ollama==1.1.0
langgraph==1.1.10
python-dotenv==1.2.2
sentence-transformers==5.4.1
SQLAlchemy==2.0.49
streamlit==1.57.0
```
