"""Saved answers and the request log, in one SQLite file."""
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

# Old answers can become wrong, so they are only reused for this long.
CACHE_HOURS = float(os.getenv("CACHE_HOURS") or 24)
PATH = Path(os.getenv("ROUTER_DB") or Path(__file__).parent.parent / "router.db")


def connect():
    db = sqlite3.connect(PATH, timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, data TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS log (id INTEGER PRIMARY KEY, time REAL NOT NULL, cost REAL NOT NULL, data TEXT NOT NULL)")
    return closing(db)


def get_cached(key):
    with connect() as db:
        row = db.execute("SELECT data FROM cache WHERE key = ?", (key,)).fetchone()
    saved = json.loads(row[0]) if row else {}
    return saved["data"] if time.time() - saved.get("time", 0) < CACHE_HOURS * 3600 else None


def save_cached(key, data):
    with connect() as db, db:
        db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps({"time": time.time(), "data": data})))


def add_log(cost, data):
    with connect() as db, db:
        db.execute("INSERT INTO log (time, cost, data) VALUES (?, ?, ?)", (time.time(), cost, json.dumps(data)))


def logs(limit=2000):
    """Oldest first. Model tests count as spending, but are not requests."""
    with connect() as db:
        rows = db.execute("SELECT time, data FROM log WHERE json_extract(data, '$.test') IS NULL ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{**json.loads(data), "time": at} for at, data in reversed(rows)]


def spent():
    with connect() as db:
        return db.execute("SELECT COALESCE(SUM(cost), 0) FROM log").fetchone()[0]
