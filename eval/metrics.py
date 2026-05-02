import re

from sqlalchemy import text


def _normalize_sql(sql: str) -> str:
    """Normalize SQL for fairer string-level comparison."""
    out = sql.lower().strip().strip(";")
    out = re.sub(r"\bas\s+\w+\b", "", out)
    out = re.sub(r"\s+", " ", out)
    return out.strip()


def _normalize_rows(rows) -> list[tuple[str, ...]]:
    """Normalize DB rows so comparison is stable across minor type differences."""
    return sorted(tuple(str(value) for value in row) for row in rows)


def _normalize_rows_ignore_column_order(rows) -> list[tuple[str, ...]]:
    """Normalize rows while ignoring column ordering within each row."""
    return sorted(tuple(sorted(str(value) for value in row)) for row in rows)


def exact_match(predicted_sql: str, expected_sql: str) -> bool:
    """Normalize and compare SQL strings."""
    return _normalize_sql(predicted_sql) == _normalize_sql(expected_sql)


def execution_accuracy(predicted_sql: str, expected_sql: str, engine) -> bool:
    """Run both queries and compare result sets."""
    try:
        with engine.connect() as conn:
            pred_raw = conn.execute(text(predicted_sql)).fetchall()
            exp_raw = conn.execute(text(expected_sql)).fetchall()

        pred_rows = _normalize_rows(pred_raw)
        exp_rows = _normalize_rows(exp_raw)
        if pred_rows == exp_rows:
            return True

        # Fallback: treat queries as equivalent when only projected column order differs.
        return _normalize_rows_ignore_column_order(pred_raw) == _normalize_rows_ignore_column_order(
            exp_raw
        )
    except Exception:
        return False
