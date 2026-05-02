import os
from hashlib import sha1


def collection_name_for_db(db_path: str) -> str:
    db_abs = os.path.abspath(db_path)
    digest = sha1(db_abs.encode("utf-8")).hexdigest()[:10]
    base = os.path.splitext(os.path.basename(db_abs))[0] or "database"
    return f"schema_{base}_{digest}"


def get_db_file_signature(db_path: str) -> dict[str, str | int | None]:
    abs_path = os.path.abspath(db_path)
    if not os.path.exists(db_path):
        return {
            "db_path": abs_path,
            "db_size_bytes": None,
            "db_mtime_ns": None,
        }

    stat = os.stat(db_path)
    return {
        "db_path": abs_path,
        "db_size_bytes": stat.st_size,
        "db_mtime_ns": stat.st_mtime_ns,
    }
