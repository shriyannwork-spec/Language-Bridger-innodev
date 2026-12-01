"""Tiny SQLite layer. The database is one file (vocab.db), nothing to install."""
import sqlite3

DB_FILE = "vocab.db"


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row  # lets us read rows like dicts
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS vocab (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   username TEXT NOT NULL,
                   term TEXT NOT NULL,
                   meaning TEXT NOT NULL,
                   native_term TEXT DEFAULT '',
                   created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                   UNIQUE(username, term)
               )"""
        )


def save_terms(username: str, terms: list[dict]) -> int:
    """Save glossary terms for a user. Duplicates are ignored. Returns how many were new."""
    saved = 0
    with get_conn() as conn:
        for t in terms:
            cur = conn.execute(
                "INSERT OR IGNORE INTO vocab (username, term, meaning, native_term) VALUES (?, ?, ?, ?)",
                (username, t.get("term", ""), t.get("meaning", ""), t.get("native_term", "")),
            )
            saved += cur.rowcount
    return saved


def get_terms(username: str, limit: int = 50) -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT term, meaning, native_term FROM vocab WHERE username = ? ORDER BY id DESC LIMIT ?",
            (username, limit),
        ).fetchall()
    return [dict(r) for r in rows]
