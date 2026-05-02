import argparse
import sqlite3


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("db_path", help="Path to a SQLite .db/.sqlite file")
    args = parser.parse_args()

    conn = sqlite3.connect(args.db_path)
    cur = conn.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")]
    print("tables:", tables)
    for t in tables:
        cols = [r[1] for r in cur.execute(f"PRAGMA table_info('{t}');")]
        print(f"- {t}: {cols}")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

