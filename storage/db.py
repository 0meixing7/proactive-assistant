"""
=============================================================================
本地 SQLite 存储层：建表、连接、通用读写
=============================================================================
一个库管三件事，都在 data/assistant.db：

  jobs   —— 定时/事件触发的任务队列（主动性的"闹钟"）
  runs   —— 每次运行的观测记录（触发来源、节点、工具、token、耗时）
  facts  —— 长期记忆（subject / predicate / value + FTS5 全文索引）

TODO 数据仍走 data/todos.json（P0-B 再迁），一次只改一层，图逻辑不动。

并发：调度线程和主线程各持一个连接，都用 WAL + busy_timeout 兜住，
写冲突交给 SQLite 自己排队，读不阻塞。
=============================================================================
"""
from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime

from config import DATA_DIR, DB_PATH

# ---------------------------------------------------------------------------
# 表结构（全部 IF NOT EXISTS，可重复执行）
# ---------------------------------------------------------------------------
SCHEMA_STATEMENTS = [
    # ---- 定时任务 ----
    """
    CREATE TABLE IF NOT EXISTS jobs (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        name           TEXT    NOT NULL UNIQUE,
        kind           TEXT    NOT NULL,              -- daily / interval / once
        spec           TEXT    NOT NULL,              -- JSON，如 {"at": "08:30"}
        payload        TEXT    NOT NULL DEFAULT '{}', -- JSON，触发时交给 Agent 的上下文
        enabled        INTEGER NOT NULL DEFAULT 1,
        next_run_at    TEXT,                          -- ISO 时间，到点才被扫出来
        last_run_at    TEXT,
        last_status    TEXT,                          -- ok / error / skipped
        last_result    TEXT,
        last_idem_key  TEXT,                          -- 幂等键：同一槽位只触发一次
        created_at     TEXT    NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_jobs_due ON jobs(enabled, next_run_at)",
    # ---- 运行记录 ----
    """
    CREATE TABLE IF NOT EXISTS runs (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id       TEXT    NOT NULL,
        thread_id    TEXT    NOT NULL,
        trigger_type TEXT    NOT NULL,   -- user / scheduler / manual
        job_name     TEXT,
        node         TEXT,
        tool         TEXT,
        status       TEXT    NOT NULL,   -- ok / error / interrupted
        tokens_in    INTEGER NOT NULL DEFAULT 0,
        tokens_out   INTEGER NOT NULL DEFAULT 0,
        latency_ms   INTEGER NOT NULL DEFAULT 0,
        error        TEXT,
        created_at   TEXT    NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_runs_trigger ON runs(trigger_type, created_at)",
    # ---- 键值小仓库（同步游标、功能开关之类）----
    """
    CREATE TABLE IF NOT EXISTS kv (
        key        TEXT PRIMARY KEY,
        value      TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    # ---- 长期记忆 ----
    """
    CREATE TABLE IF NOT EXISTS facts (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id     TEXT    NOT NULL,
        subject     TEXT    NOT NULL,
        predicate   TEXT    NOT NULL,
        value       TEXT    NOT NULL,
        importance  REAL    NOT NULL DEFAULT 0.5,
        source      TEXT,
        created_at  TEXT    NOT NULL,
        updated_at  TEXT    NOT NULL,
        expires_at  TEXT,
        last_access TEXT,
        is_active   INTEGER NOT NULL DEFAULT 1
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS ux_facts_active "
    "ON facts(user_id, subject, predicate) WHERE is_active = 1",
    # FTS5 外部内容表：只存索引，正文仍在 facts 里，靠下面三个触发器同步
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts
    USING fts5(subject, predicate, value, content='facts', content_rowid='id')
    """,
    """
    CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
        INSERT INTO facts_fts(rowid, subject, predicate, value)
        VALUES (new.id, new.subject, new.predicate, new.value);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
        INSERT INTO facts_fts(facts_fts, rowid, subject, predicate, value)
        VALUES ('delete', old.id, old.subject, old.predicate, old.value);
        INSERT INTO facts_fts(rowid, subject, predicate, value)
        VALUES (new.id, new.subject, new.predicate, new.value);
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
        INSERT INTO facts_fts(facts_fts, rowid, subject, predicate, value)
        VALUES ('delete', old.id, old.subject, old.predicate, old.value);
    END
    """,
]

_conn: sqlite3.Connection | None = None
_conn_lock = threading.Lock()


# ---------------------------------------------------------------------------
# 时间工具
# ---------------------------------------------------------------------------
def now_iso(moment: datetime | None = None) -> str:
    """统一用本地时间 ISO 字符串（秒级），方便 SQL 里直接字符串比较。"""
    return (moment or datetime.now()).strftime("%Y-%m-%dT%H:%M:%S")


# ---------------------------------------------------------------------------
# 连接
# ---------------------------------------------------------------------------
def connect() -> sqlite3.Connection:
    """返回进程内单例连接；首次调用时自动建库建表。"""
    global _conn
    with _conn_lock:
        if _conn is None:
            os.makedirs(DATA_DIR, exist_ok=True)
            conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA foreign_keys=ON")
            init_db(conn)
            _conn = conn
        return _conn


def close() -> None:
    """关闭连接（测试或进程退出时用）。"""
    global _conn
    with _conn_lock:
        if _conn is not None:
            _conn.close()
            _conn = None


def init_db(conn: sqlite3.Connection | None = None) -> None:
    """建表。幂等，可以反复调用。"""
    conn = conn or connect()
    for statement in SCHEMA_STATEMENTS:
        conn.execute(statement)
    conn.commit()


# ---------------------------------------------------------------------------
# 通用读写
# ---------------------------------------------------------------------------
def query(sql: str, params: tuple = ()) -> list[dict]:
    cur = connect().execute(sql, params)
    return [dict(row) for row in cur.fetchall()]


def query_one(sql: str, params: tuple = ()) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


def execute(sql: str, params: tuple = ()) -> int:
    """执行写语句并提交，返回 lastrowid（无则返回受影响行数）。"""
    conn = connect()
    cur = conn.execute(sql, params)
    conn.commit()
    return cur.lastrowid if cur.lastrowid else cur.rowcount


# ---------------------------------------------------------------------------
# 运行记录
# ---------------------------------------------------------------------------
def record_run(
    run_id: str,
    thread_id: str,
    trigger_type: str,
    status: str,
    job_name: str | None = None,
    node: str | None = None,
    tool: str | None = None,
    tokens_in: int = 0,
    tokens_out: int = 0,
    latency_ms: int = 0,
    error: str | None = None,
) -> int:
    return execute(
        """
        INSERT INTO runs
            (run_id, thread_id, trigger_type, job_name, node, tool,
             status, tokens_in, tokens_out, latency_ms, error, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id, thread_id, trigger_type, job_name, node, tool,
            status, tokens_in, tokens_out, latency_ms, error, now_iso(),
        ),
    )


def scheduler_runs_today(day: str | None = None) -> int:
    """今天已经触发过几次（用于日预算闸）。"""
    day = day or datetime.now().strftime("%Y-%m-%d")
    row = query_one(
        "SELECT COUNT(*) AS n FROM runs "
        "WHERE trigger_type = 'scheduler' AND created_at LIKE ?",
        (f"{day}%",),
    )
    return int(row["n"]) if row else 0


# ---------------------------------------------------------------------------
# 键值小仓库（同步游标、开关、一次性标记）
# ---------------------------------------------------------------------------
def get_kv(key: str, default: str | None = None) -> str | None:
    row = query_one("SELECT value FROM kv WHERE key = ?", (key,))
    return row["value"] if row else default


def set_kv(key: str, value: str) -> None:
    execute(
        "INSERT INTO kv (key, value, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        (key, value, now_iso()),
    )
