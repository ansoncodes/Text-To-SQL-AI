import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOG_PATH = Path("logs") / "agent.log"


def _truncate(value: Any, max_chars: int = 600) -> Any:
    if isinstance(value, str) and len(value) > max_chars:
        return value[: max_chars - 3] + "..."
    return value


def log_event(event: str, **payload: Any) -> None:
    LOG_PATH.parent.mkdir(exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
    }
    for key, value in payload.items():
        record[key] = _truncate(value)

    with LOG_PATH.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record, ensure_ascii=True, default=str) + "\n")
