import sqlite3
from contextlib import closing
import config


def get_conn():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with closing(get_conn()) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                media_type TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                fake_probability REAL NOT NULL,
                details TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )""")


def add_scan(filename, media_type, label, confidence, fake_probability, details_json):
    with closing(get_conn()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO scans (filename, media_type, label, confidence, fake_probability, details) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (filename, media_type, label, confidence, fake_probability, details_json))
        return cur.lastrowid


def get_scan(scan_id):
    with closing(get_conn()) as conn:
        return conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()


def get_history(limit=200):
    with closing(get_conn()) as conn:
        return conn.execute("SELECT * FROM scans ORDER BY id DESC LIMIT ?", (limit,)).fetchall()


def delete_scan(scan_id):
    with closing(get_conn()) as conn, conn:
        conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))