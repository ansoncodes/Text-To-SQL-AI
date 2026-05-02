import os
import sys
from datetime import datetime, timezone

import chromadb
from sqlalchemy import inspect, text

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agent.observability import log_event
from database.db_utils import get_db_path, get_engine
from rag.embeddings import encode_texts, get_embedding_backend_status
from rag.index_utils import collection_name_for_db, get_db_file_signature

PERSIST_PATH = "./chroma_db"


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _format_sample_value(value: object) -> str:
    rendered = str(value).strip()
    if len(rendered) > 40:
        rendered = rendered[:37] + "..."
    return rendered


def _get_row_count(conn, table: str) -> int | None:
    try:
        query = text(f"SELECT COUNT(*) FROM {_quote_identifier(table)}")
        return int(conn.execute(query).scalar_one())
    except Exception:
        return None


def _get_index_summary(indexes: list[dict]) -> str:
    if not indexes:
        return ""

    parts: list[str] = []
    for index in indexes[:5]:
        columns = ", ".join(index.get("column_names") or [])
        if not columns:
            continue
        prefix = "UNIQUE " if index.get("unique") else ""
        parts.append(f"{prefix}{index.get('name', 'index')} ({columns})")
    return "; ".join(parts)


def _get_sample_values(conn, table: str, columns: list[dict]) -> str:
    samples: list[str] = []
    quoted_table = _quote_identifier(table)
    for column in columns[:4]:
        column_name = column["name"]
        column_type = str(column.get("type", "")).lower()
        if "blob" in column_type:
            continue

        quoted_column = _quote_identifier(column_name)
        try:
            query = text(
                f"SELECT DISTINCT {quoted_column} "
                f"FROM {quoted_table} "
                f"WHERE {quoted_column} IS NOT NULL "
                f"LIMIT 3"
            )
            values = [row[0] for row in conn.execute(query).fetchall()]
        except Exception:
            continue

        cleaned = [_format_sample_value(value) for value in values if str(value).strip()]
        if cleaned:
            samples.append(f"{column_name}: {', '.join(cleaned)}")
        if len(samples) >= 3:
            break

    return "; ".join(samples)


def _build_table_doc(
    table: str,
    columns: list[dict],
    foreign_keys: list[dict],
    indexes: list[dict],
    row_count: int | None,
    sample_values: str,
) -> str:
    parts = []
    for column in columns:
        flags = []
        if column.get("primary_key"):
            flags.append("PK")
        if not column.get("nullable", True):
            flags.append("NOT NULL")
        suffix = f", {', '.join(flags)}" if flags else ""
        parts.append(f"{column['name']} ({str(column['type'])}{suffix})")
    col_str = ", ".join(parts)

    fk_parts = []
    for fk in foreign_keys:
        constrained = fk.get("constrained_columns") or []
        referred_table = fk.get("referred_table")
        referred_cols = fk.get("referred_columns") or []
        if constrained and referred_table and referred_cols:
            fk_parts.append(
                f"{table}.{constrained[0]} -> {referred_table}.{referred_cols[0]}"
            )

    row_count_str = f" Row count hint: {row_count} rows." if row_count is not None else ""
    fk_str = f" Foreign keys: {', '.join(fk_parts)}." if fk_parts else ""
    index_summary = _get_index_summary(indexes)
    index_str = f" Indexes: {index_summary}." if index_summary else ""
    sample_str = f" Sample values: {sample_values}." if sample_values else ""
    return (
        f"Table: {table}. Columns: {col_str}.{row_count_str}"
        f"{fk_str}{index_str}{sample_str}"
    )


def build_schema_index(db_path: str | None = None) -> int:
    """Index all schema table descriptions into persistent Chroma DB."""
    db_path = db_path or get_db_path()
    engine = get_engine(db_path)
    inspector = inspect(engine)

    client = chromadb.PersistentClient(path=PERSIST_PATH)
    collection_name = collection_name_for_db(db_path)
    backend_status = get_embedding_backend_status()
    metadata = {
        "embedding_backend": backend_status["backend"],
        "indexed_at": datetime.now(timezone.utc).isoformat(),
        **get_db_file_signature(db_path),
    }

    try:
        collection = client.get_collection(collection_name)
        existing_backend = (collection.metadata or {}).get("embedding_backend")
        if existing_backend and existing_backend != backend_status["backend"]:
            client.delete_collection(collection_name)
            collection = client.get_or_create_collection(
                collection_name,
                metadata=metadata,
            )
    except Exception:
        collection = client.get_or_create_collection(collection_name, metadata=metadata)

    docs: list[str] = []
    ids: list[str] = []
    with engine.connect() as conn:
        for table in inspector.get_table_names():
            if table.startswith("sqlite_"):
                continue
            columns = inspector.get_columns(table)
            foreign_keys = inspector.get_foreign_keys(table)
            indexes = inspector.get_indexes(table)
            row_count = _get_row_count(conn, table)
            sample_values = _get_sample_values(conn, table, columns)
            docs.append(
                _build_table_doc(
                    table,
                    columns,
                    foreign_keys,
                    indexes,
                    row_count,
                    sample_values,
                )
            )
            ids.append(table)

    embeddings = encode_texts(docs)
    collection.modify(metadata={**metadata, "table_count": len(docs)})
    try:
        existing_ids = collection.get(include=[]).get("ids", [])
        stale_ids = [existing_id for existing_id in existing_ids if existing_id not in ids]
        if stale_ids:
            collection.delete(ids=stale_ids)
        collection.upsert(documents=docs, embeddings=embeddings, ids=ids)
    except Exception:
        client.delete_collection(collection_name)
        collection = client.get_or_create_collection(
            collection_name,
            metadata={**metadata, "table_count": len(docs)},
        )
        collection.upsert(documents=docs, embeddings=embeddings, ids=ids)

    log_event(
        "schema_index_built",
        db_path=db_path,
        table_count=len(docs),
        embedding_backend=backend_status["backend"],
    )
    return len(docs)


if __name__ == "__main__":
    count = build_schema_index()
    print(f"Indexed {count} tables for DB: {get_db_path()}")
