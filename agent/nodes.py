import os
import re
from ast import literal_eval
from functools import lru_cache
from typing import Any, Iterable

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from sqlalchemy import inspect, text

from agent.observability import log_event
from agent.state import AgentState
from database.db_utils import get_engine
from rag.retriever import retrieve_schema

load_dotenv()


def _get_llm():
    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_api_key:
        return ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    model = os.getenv("OLLAMA_MODEL", "llama3")
    return ChatOllama(model=model, temperature=0)


def _clean_sql(raw: str) -> str:
    text_out = raw.strip()
    text_out = re.sub(r"^```sql\s*", "", text_out, flags=re.IGNORECASE)
    text_out = re.sub(r"^```\s*", "", text_out)
    text_out = re.sub(r"\s*```$", "", text_out)
    return text_out.strip()


def _history_as_text(messages: Iterable[BaseMessage]) -> str:
    lines: list[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            role = "USER"
        elif isinstance(message, AIMessage):
            role = "ASSISTANT"
        else:
            role = "SYSTEM"
        content = getattr(message, "content", "")
        lines.append(f"{role}: {str(content).strip()}")
    if not lines:
        return ""
    return "Previous conversation:\n" + "\n".join(lines)


def _strip_sql_comments(sql: str) -> str:
    no_block_comments = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"--.*?$", " ", no_block_comments, flags=re.MULTILINE).strip()


def _is_read_only_sql(sql: str) -> bool:
    cleaned = _strip_sql_comments(sql)
    statements = [part.strip() for part in cleaned.split(";") if part.strip()]
    if len(statements) != 1:
        return False

    statement = statements[0].lower()
    if not (statement.startswith("select") or statement.startswith("with")):
        return False

    forbidden = re.search(
        r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|"
        r"vacuum|reindex|analyze|begin|commit|rollback|savepoint|release|pragma)\b",
        statement,
    )
    return forbidden is None


def _normalize_identifier(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "", value.lower())
    if normalized.endswith("s") and len(normalized) > 3:
        return normalized[:-1]
    return normalized


@lru_cache(maxsize=16)
def _get_schema_snapshot(db_path: str) -> dict[str, list[str]]:
    engine = get_engine(db_path)
    inspector = inspect(engine)
    snapshot: dict[str, list[str]] = {}
    for table_name in inspector.get_table_names():
        if table_name.startswith("sqlite_"):
            continue
        snapshot[table_name] = [column["name"] for column in inspector.get_columns(table_name)]
    return snapshot


def _current_schema_snapshot() -> dict[str, list[str]]:
    db_path = os.getenv("DB_PATH", "").strip() or "database/chinook.db"
    return _get_schema_snapshot(db_path)


def _find_referenced_table(question: str, schema: dict[str, list[str]]) -> str | None:
    normalized_question = {
        _normalize_identifier(token)
        for token in re.findall(r"[A-Za-z0-9_]+", question)
    }
    alias_map = {
        "item": "products",
        "items": "products",
        "product": "products",
        "products": "products",
        "customer": "customers",
        "customers": "customers",
        "order": "orders",
        "orders": "orders",
    }
    for alias, table_name in alias_map.items():
        if alias in normalized_question and table_name in schema:
            return table_name

    for table_name in schema:
        if _normalize_identifier(table_name) in normalized_question:
            return table_name
    return None


def _looks_like_db_question(question: str) -> bool:
    normalized_question = question.strip().lower()
    if not normalized_question:
        return False

    metadata_terms = ("table", "tables", "column", "columns", "schema", "database", "field", "fields")
    data_verbs = (
        "list",
        "show",
        "find",
        "count",
        "how many",
        "what is",
        "what are",
        "top",
        "highest",
        "lowest",
        "average",
        "sum",
        "total",
    )
    if any(term in normalized_question for term in metadata_terms):
        return True
    if any(normalized_question.startswith(verb) for verb in data_verbs):
        return True

    schema = _current_schema_snapshot()
    question_tokens = {
        _normalize_identifier(token)
        for token in re.findall(r"[A-Za-z0-9_]+", question)
    }
    table_tokens = {_normalize_identifier(table_name) for table_name in schema}
    column_tokens = {
        _normalize_identifier(column_name)
        for columns in schema.values()
        for column_name in columns
    }
    return bool(question_tokens.intersection(table_tokens | column_tokens))


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _build_column_listing_sql(table_name: str | None, schema: dict[str, list[str]]) -> str | None:
    rows: list[str] = []
    table_names = [table_name] if table_name else list(schema.keys())
    for current_table in table_names:
        for column_name in schema.get(current_table, []):
            rows.append(
                "SELECT "
                f"{_sql_literal(current_table)} AS table_name, "
                f"{_sql_literal(column_name)} AS column_name"
            )
    if not rows:
        return None
    return " UNION ALL ".join(rows) + " ORDER BY table_name, column_name;"


def _build_table_preview_sql(table_name: str, schema: dict[str, list[str]]) -> str | None:
    columns = schema.get(table_name, [])
    if not columns:
        return None

    preferred_columns = [
        column_name
        for column_name in columns
        if any(key in column_name.lower() for key in ("name", "title", "category", "price", "city", "date", "quantity"))
    ]
    id_columns = [column_name for column_name in columns if column_name.lower().endswith("id")]
    selected_columns: list[str] = []
    for column_name in id_columns + preferred_columns + columns:
        if column_name not in selected_columns:
            selected_columns.append(column_name)
        if len(selected_columns) >= 4:
            break

    order_column = "name" if "name" in columns else selected_columns[0]
    select_clause = ", ".join(selected_columns)
    return f"SELECT {select_clause} FROM {table_name} ORDER BY {order_column} LIMIT 25;"


def _maybe_generate_schema_sql(question: str) -> str | None:
    normalized_question = question.lower()
    schema = _current_schema_snapshot()
    referenced_table = _find_referenced_table(question, schema)

    if "table" in normalized_question and any(
        phrase in normalized_question for phrase in ("what are", "list", "show", "which")
    ):
        return (
            "SELECT name AS table_name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
        )

    if any(term in normalized_question for term in ("column", "columns", "field", "fields", "schema")):
        return _build_column_listing_sql(referenced_table, schema)

    if referenced_table and any(normalized_question.startswith(prefix) for prefix in ("list", "show")):
        return _build_table_preview_sql(referenced_table, schema)

    return None


def _maybe_format_schema_answer(question: str, result_rows: str) -> str | None:
    normalized_question = question.lower()
    if not any(term in normalized_question for term in ("table", "tables", "column", "columns", "field", "fields", "schema")):
        return None

    try:
        rows = literal_eval(result_rows)
    except Exception:
        return None

    if not isinstance(rows, list):
        return None

    if rows and all(isinstance(row, tuple) and len(row) == 1 for row in rows):
        values = [str(row[0]) for row in rows]
        if "table" in normalized_question:
            return "The tables are: " + ", ".join(values) + "."

    if rows and all(isinstance(row, tuple) and len(row) == 2 for row in rows):
        grouped: dict[str, list[str]] = {}
        for table_name, column_name in rows:
            grouped.setdefault(str(table_name), []).append(str(column_name))

        referenced_table = _find_referenced_table(question, _current_schema_snapshot())
        if referenced_table and referenced_table in grouped:
            return (
                f"The columns in `{referenced_table}` are: "
                + ", ".join(grouped[referenced_table])
                + "."
            )

        parts = [
            f"`{table_name}`: {', '.join(columns)}"
            for table_name, columns in grouped.items()
        ]
        return "The database columns are:\n" + "\n".join(parts)

    return None


def check_relevance(state: AgentState) -> dict[str, Any]:
    if _looks_like_db_question(state["question"]):
        log_event(
            "relevance_checked",
            question=state["question"],
            is_relevant=True,
            source="heuristic",
        )
        return {"is_relevant": True}

    prompt = (
        "Decide whether the user is asking a question that should be answered from a SQL "
        "database. Respond with only YES or NO.\n"
        f"Question: {state['question']}"
    )
    try:
        response = _get_llm().invoke([HumanMessage(content=prompt)])
        answer = response.content.strip().upper()
        is_relevant = answer.startswith("YES")
        log_event(
            "relevance_checked",
            question=state["question"],
            is_relevant=is_relevant,
            source="llm",
        )
        return {"is_relevant": is_relevant}
    except Exception as exc:
        log_event("relevance_check_failed", question=state["question"], error=str(exc))
        return {
            "is_relevant": False,
            "error": f"LLM backend unavailable: {exc}",
            "final_answer": (
                "I could not reach the LLM backend. Set GROQ_API_KEY in .env "
                "or run a local Ollama server."
            ),
        }


def handle_irrelevant(state: AgentState) -> dict[str, Any]:
    return {
        "final_answer": (
            "I can help with questions that can be answered from the active SQLite database. "
            "Try asking about tables, counts, filters, trends, or summaries from your data."
        )
    }


def retrieve_schema_node(state: AgentState) -> dict[str, Any]:
    schema_context = retrieve_schema(state["question"], top_k=6)
    return {"schema_context": schema_context}


def generate_sql(state: AgentState) -> dict[str, Any]:
    schema_sql = _maybe_generate_schema_sql(state["question"])
    if schema_sql:
        log_event(
            "sql_generated",
            question=state["question"],
            attempts=state.get("attempts", 0),
            sql_query=schema_sql,
            source="schema_shortcut",
        )
        return {"sql_query": schema_sql, "error": ""}

    history = _history_as_text(state.get("messages", []))
    retry_context = ""
    if state.get("error"):
        previous_sql = state.get("sql_query", "").strip() or "[empty]"
        retry_context = (
            "Previous attempt failed. Correct the SQL using the execution feedback below.\n"
            f"Previous SQL:\n{previous_sql}\n"
            f"Execution error:\n{state['error']}\n\n"
        )

    system_prompt = (
        "You write SQLite queries for the current database.\n"
        "Use only tables and columns from the provided schema context.\n"
        "Return ONLY a single read-only SQL query with no explanation.\n\n"
        "Guidelines:\n"
        "- The query must be safe and read-only. Never use INSERT, UPDATE, DELETE, DROP, ALTER, PRAGMA, or multiple statements.\n"
        "- Do not use SELECT *.\n"
        "- Prefer explicit column names and clear aliases.\n"
        "- For top/most queries, include ORDER BY ... DESC and LIMIT.\n"
        "- If a question says each/all entities, LEFT JOIN is usually safer.\n"
        "- Use the closest matching table when the user uses near-synonyms like items/products or buyers/customers.\n"
        "- If dates are involved, use SQLite date functions when needed.\n\n"
        f"Schema context:\n{state.get('schema_context', '')}\n\n"
        f"{retry_context}"
        f"{history}\n\n"
        "Examples:\n"
        "Q: How many rows are in table users?\n"
        "A: SELECT COUNT(*) AS row_count FROM users;\n\n"
        "Q: List top 5 products by revenue.\n"
        "A: SELECT p.name, SUM(oi.quantity * oi.unit_price) AS revenue "
        "FROM products p "
        "JOIN order_items oi ON p.id = oi.product_id "
        "GROUP BY p.id, p.name "
        "ORDER BY revenue DESC LIMIT 5;\n\n"
        "Q: Show monthly revenue for 2024.\n"
        "A: SELECT strftime('%Y-%m', o.order_date) AS month, SUM(o.total_amount) AS revenue "
        "FROM orders o "
        "WHERE strftime('%Y', o.order_date) = '2024' "
        "GROUP BY month ORDER BY month;\n\n"
        "Q: Which category has the most items?\n"
        "A: SELECT c.name, COUNT(i.id) AS item_count "
        "FROM categories c "
        "LEFT JOIN items i ON c.id = i.category_id "
        "GROUP BY c.id, c.name "
        "ORDER BY item_count DESC LIMIT 1;\n\n"
        "Q: List products.\n"
        "A: SELECT product_id, name, category, price FROM products ORDER BY name;\n"
    )
    user_prompt = f"Question: {state['question']}"
    try:
        response = _get_llm().invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        sql_query = _clean_sql(str(response.content))
        log_event(
            "sql_generated",
            question=state["question"],
            attempts=state.get("attempts", 0),
            sql_query=sql_query,
            had_retry_context=bool(retry_context),
        )
        return {"sql_query": sql_query, "error": ""}
    except Exception as exc:
        log_event(
            "sql_generation_failed",
            question=state["question"],
            attempts=state.get("attempts", 0),
            error=str(exc),
        )
        return {
            "error": f"LLM backend unavailable during SQL generation: {exc}",
            "attempts": state.get("attempts", 0) + 1,
            "final_answer": (
                "I could not generate SQL because the LLM backend is unavailable. "
                "Configure GROQ_API_KEY or start Ollama."
            ),
        }


def execute_and_validate(state: AgentState) -> dict[str, Any]:
    sql_query = state.get("sql_query", "").strip()
    if not sql_query:
        attempts = state.get("attempts", 0) + 1
        log_event(
            "sql_execution_blocked",
            question=state.get("question", ""),
            attempts=attempts,
            reason="empty_sql",
        )
        if attempts >= 3:
            return {
                "attempts": attempts,
                "error": "Empty SQL generated.",
                "final_answer": "I could not generate a valid query.",
            }
        return {"attempts": attempts, "error": "Empty SQL generated."}

    if not _is_read_only_sql(sql_query):
        attempts = state.get("attempts", 0) + 1
        error = "Only a single read-only SELECT query is allowed."
        log_event(
            "sql_execution_blocked",
            question=state.get("question", ""),
            attempts=attempts,
            reason=error,
            sql_query=sql_query,
        )
        if attempts >= 3:
            return {
                "attempts": attempts,
                "error": error,
                "final_answer": "I could not generate a safe read-only query.",
            }
        return {"attempts": attempts, "error": error}

    engine = get_engine()
    try:
        with engine.connect() as conn:
            rows = conn.execute(text(sql_query)).fetchall()
        log_event(
            "sql_executed",
            question=state.get("question", ""),
            attempts=state.get("attempts", 0),
            sql_query=sql_query,
            row_count=len(rows),
        )
        return {"query_result": str(rows), "error": ""}
    except Exception as exc:
        attempts = state.get("attempts", 0) + 1
        log_event(
            "sql_execution_failed",
            question=state.get("question", ""),
            attempts=attempts,
            sql_query=sql_query,
            error=str(exc),
        )
        if attempts >= 3:
            return {
                "attempts": attempts,
                "error": str(exc),
                "final_answer": "I could not generate a valid query.",
            }
        return {"attempts": attempts, "error": str(exc)}


def format_response(state: AgentState) -> dict[str, Any]:
    result_rows = state.get("query_result", "[]")
    schema_answer = _maybe_format_schema_answer(state.get("question", ""), result_rows)
    if schema_answer:
        return {"final_answer": schema_answer, "messages": [AIMessage(content=schema_answer)]}

    prompt = (
        "Convert the SQL query result into a concise and friendly answer.\n"
        f"User question: {state.get('question', '')}\n"
        f"Raw SQL result: {result_rows}\n"
        "Answer in plain English."
    )
    try:
        response = _get_llm().invoke([HumanMessage(content=prompt)])
        answer = str(response.content).strip()
        return {"final_answer": answer, "messages": [AIMessage(content=answer)]}
    except Exception:
        answer = f"Raw result: {result_rows}"
        return {"final_answer": answer, "messages": [AIMessage(content=answer)]}
