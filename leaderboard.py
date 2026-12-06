"""Tiny SQLite leaderboard. Point LEADERBOARD_DB at a path on the EBS data volume."""
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pandas as pd

DB = Path(os.getenv("LEADERBOARD_DB", "data/leaderboard.db"))


def _conn():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=10)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("""CREATE TABLE IF NOT EXISTS runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        mode TEXT NOT NULL, name TEXT NOT NULL,
        score INTEGER NOT NULL, created_at INTEGER NOT NULL)""")
    c.execute("CREATE INDEX IF NOT EXISTS idx_runs_mode_score ON runs(mode, score DESC)")
    return c


def clean_name(name):
    name = re.sub(r"[^\w .'-]", "", name or "").strip()[:20]
    return name or "Anonymous"


def add_run(mode, name, score):
    with closing(_conn()) as c, c:   # inner `c` commits the transaction
        c.execute("INSERT INTO runs (mode, name, score, created_at) VALUES (?, ?, ?, ?)",
                  (mode, clean_name(name), int(score), int(time.time())))


def top_runs(mode="versus", limit=20):
    with closing(_conn()) as c:
        rows = c.execute("SELECT name, score, created_at FROM runs WHERE mode = ? "
                         "ORDER BY score DESC, created_at ASC LIMIT ?", (mode, limit)).fetchall()
    df = pd.DataFrame(rows, columns=["Name", "Score", "ts"])
    df["Date"] = pd.to_datetime(df.ts, unit="s").dt.strftime("%b %d")
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df.drop(columns="ts")