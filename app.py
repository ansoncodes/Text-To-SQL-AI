import os
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from agent.graph import build_graph
from database.db_utils import DEFAULT_DB_PATH, ensure_db, get_db_path, set_db_path
from rag.embeddings import get_embedding_backend_status
from rag.schema_indexer import build_schema_index
from rag.retriever import get_schema_status

DB_DIR = Path("database")
DB_DIR.mkdir(exist_ok=True)
LOG_PATH = Path("logs") / "agent.log"

def _chinook_label() -> str:
    chinook_exists = os.path.exists(DEFAULT_DB_PATH)
    return "Chinook sample (local)" if chinook_exists else "Chinook sample (download)"


def _list_sqlite_files() -> list[str]:
    patterns = ("*.db", "*.sqlite", "*.sqlite3")
    files: list[str] = []
    for pattern in patterns:
        files.extend(str(p).replace("\\", "/") for p in DB_DIR.glob(pattern))
    # Remove duplicates while preserving order
    return list(dict.fromkeys(sorted(files)))


def _db_choices() -> dict[str, str]:
    """
    Map UI labels -> db paths.

    Always include Chinook even if the file isn't present yet.
    """
    files = _list_sqlite_files()
    chinook_path = DEFAULT_DB_PATH.replace("\\", "/")

    # Always include Chinook, but don't duplicate it if the file exists in the folder list.
    choices: dict[str, str] = {_chinook_label(): chinook_path}
    for f in files:
        if os.path.normpath(f) == os.path.normpath(chinook_path):
            continue
        choices[f] = f
    return choices


def _chat_history_to_messages(chat_history: list[dict[str, str]]) -> list[HumanMessage | AIMessage]:
    messages: list[HumanMessage | AIMessage] = []
    for message in chat_history:
        role = message.get("role")
        content = message.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _db_file_status(db_path: str) -> tuple[bool, str]:
    if os.path.exists(db_path):
        return True, "Local file is ready."
    if os.path.normpath(db_path) == os.path.normpath(DEFAULT_DB_PATH):
        return False, "Will download Chinook when you activate it."
    return False, "Database file is missing."


def _schema_status_label(schema_status: dict) -> tuple[str, str]:
    if not schema_status["exists"]:
        return "Missing", "A new index will be built when you click Use DB."
    if schema_status.get("is_stale"):
        return "Out of date", "The database file changed, so the index will be rebuilt automatically."
    return "Ready", "The current schema index matches this database file."

st.set_page_config(page_title="Text-To-SQL-AI", page_icon=":card_file_box:", layout="centered")
st.title(":card_file_box: Text-To-SQL-AI")
st.caption(f"Ask questions about your SQLite database in plain English. DB: {get_db_path()}")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
if "selected_db" not in st.session_state:
    st.session_state.selected_db = get_db_path()

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sql"):
            with st.expander("View SQL"):
                st.code(msg["sql"], language="sql")

if question := st.chat_input("e.g. Who are the top 5 customers by total spend?"):
    history_messages = _chat_history_to_messages(st.session_state.chat_history)
    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = st.session_state.graph.invoke(
                {
                    "question": question,
                    "messages": history_messages,
                    "attempts": 0,
                    "is_relevant": False,
                    "force_relevant": False,
                    "schema_context": "",
                    "sql_query": "",
                    "query_result": "",
                    "final_answer": "",
                    "error": "",
                }
            )

        answer = result.get(
            "final_answer",
            "Sorry, I could not answer that. Try rephrasing your question.",
        )
        sql = result.get("sql_query", "")
        err = result.get("error", "")
        st.markdown(answer)

        if sql:
            with st.expander("View SQL"):
                st.code(sql, language="sql")
        if err:
            with st.expander("View error"):
                st.code(err)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "sql": sql}
        )

with st.sidebar:
    st.header("Database")

    uploaded_db = st.file_uploader(
        "Upload SQLite DB",
        type=["db", "sqlite", "sqlite3"],
        help="Upload a .db/.sqlite file to the local database folder.",
    )
    if uploaded_db is not None:
        save_path = DB_DIR / uploaded_db.name
        with open(save_path, "wb") as f:
            f.write(uploaded_db.getbuffer())
        st.success(f"Uploaded: {save_path.as_posix()}")

    db_files = _list_sqlite_files()
    choices = _db_choices()
    labels = list(choices.keys())
    current = get_db_path().replace("\\", "/")
    current_label = (
        _chinook_label()
        if os.path.normpath(current) == os.path.normpath(DEFAULT_DB_PATH)
        else current
    )
    default_idx = labels.index(current_label) if current_label in labels else 0
    selected_label = st.selectbox("Choose active DB", labels, index=default_idx)
    st.session_state.selected_db = choices[selected_label]
    selected_db = st.session_state.selected_db

    file_exists, file_status = _db_file_status(selected_db)
    schema_status = get_schema_status(selected_db)
    embed_status = get_embedding_backend_status()
    schema_label, schema_caption = _schema_status_label(schema_status)

    st.caption("Current status")
    st.write(f"Active DB: `{current}`")
    st.write(f"Selected DB: `{selected_db}`")
    st.write(f"DB file: {'Ready' if file_exists else 'Pending'}")
    st.caption(file_status)
    st.write(f"Schema index: {schema_label}")
    if schema_status["exists"]:
        indexed_tables = schema_status["metadata"].get("table_count", schema_status["document_count"])
        indexed_at = schema_status["metadata"].get("indexed_at", "unknown")
        st.caption(f"Indexed tables: {indexed_tables} | Indexed at: {indexed_at}")
    st.caption(schema_caption)
    st.write(f"Retrieval backend: `{embed_status['backend']}`")
    st.caption(embed_status["detail"])
    st.caption(f"Logs: `{LOG_PATH.as_posix()}`")

    with st.expander("Advanced"):
        force_reindex = st.checkbox(
            "Force rebuild index",
            value=False,
            help="Use this only if you want to rebuild the schema index manually.",
        )

    if st.button("Use DB", use_container_width=True):
        # If user picks Chinook and it's missing, download it automatically.
        ensure_db(selected_db)
        set_db_path(selected_db)

        indexed_tables = None
        refreshed_status = get_schema_status(selected_db)
        needs_index = force_reindex or refreshed_status.get("needs_rebuild", not refreshed_status["exists"])
        if needs_index:
            spinner_text = (
                "Rebuilding schema index..."
                if force_reindex or refreshed_status.get("is_stale")
                else "Building schema index..."
            )
            with st.spinner(spinner_text):
                indexed_tables = build_schema_index(selected_db)

        st.session_state.chat_history = []
        if indexed_tables is None:
            st.success(f"Active DB set to: {selected_db}")
        else:
            st.success(
                f"Active DB set to: {selected_db} | Schema index refreshed for {indexed_tables} tables."
            )
        st.rerun()

    # Index management is handled by "Use DB" (with optional forced rebuild).

    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()
