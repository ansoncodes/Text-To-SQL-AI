import os
import urllib.request

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_PATH = os.path.join(ROOT_DIR, ".env")
# Load defaults from .env, but never override an explicit process env var (e.g. Streamlit DB switch).
load_dotenv(dotenv_path=ENV_PATH, override=False)

DEFAULT_DB_DIR = "database"
DEFAULT_DB_PATH = os.path.join(DEFAULT_DB_DIR, "chinook.db")
CHINOOK_URL = (
    "https://github.com/lerocha/chinook-database/raw/master/"
    "ChinookDatabase/DataSources/Chinook_Sqlite.sqlite"
)


def get_db_path() -> str:
    """Return the SQLite DB path from env (defaults to Chinook path)."""
    return os.getenv("DB_PATH", DEFAULT_DB_PATH).strip() or DEFAULT_DB_PATH


def set_db_path(db_path: str) -> None:
    """Set active SQLite DB path for current process."""
    os.environ["DB_PATH"] = db_path


def ensure_db(db_path: str | None = None) -> str:
    """
    Ensure the configured SQLite database exists.

    If using the default Chinook path and file is missing, download it automatically.
    For custom DB paths, raise a clear error when the file does not exist.
    """
    target_path = db_path or get_db_path()
    if os.path.exists(target_path):
        return target_path

    if os.path.normpath(target_path) == os.path.normpath(DEFAULT_DB_PATH):
        os.makedirs(DEFAULT_DB_DIR, exist_ok=True)
        urllib.request.urlretrieve(CHINOOK_URL, target_path)
        print("Chinook DB downloaded.")
        return target_path

    raise FileNotFoundError(
        f"Database not found at '{target_path}'. Set DB_PATH in .env to a valid SQLite file."
    )


def get_engine(db_path: str | None = None) -> Engine:
    """Return a SQLAlchemy engine for the configured SQLite database."""
    resolved_path = ensure_db(db_path)
    return create_engine(f"sqlite:///{resolved_path}", future=True)
