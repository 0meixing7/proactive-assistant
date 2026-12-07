"""
=============================================================================
短期记忆：CheckPoint（落盘）+ Store（用户偏好）
=============================================================================

SqliteSaver (CheckPoint):
  - 每个 thread_id 维护独立的对话状态快照，落 data/assistant.db
  - 重启进程后同一 thread 的上下文还在——这是"助理"和"一次会话"
    的分水岭，也是定时触发能和用户共享同一条会话线的前提
  - 与调度线程共用文件库，靠 WAL + busy_timeout 处理并发

InMemoryStore (长期记忆的旧实现):
  - 跨对话持久化 key -> value，存用户偏好
  - 结构化的长期事实已迁到 memory/facts.py（facts 表），
    这里保留 Store 只是为了向后兼容 get_user_prefs 工具

注意：CheckPoint 连接必须 check_same_thread=False，因为调度线程
也会 invoke 同一张图。
=============================================================================
"""
from __future__ import annotations

import sqlite3
import threading

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.memory import InMemoryStore

from config import DB_PATH, STORE_NAMESPACE

_lock = threading.Lock()
_checkpointer: SqliteSaver | None = None
_store: InMemoryStore | None = None


def create_checkpointer() -> SqliteSaver:
    """
    创建落盘的短期记忆检查点存储器（进程内单例）。

    同一个 SqliteSaver 实例会被主线程和调度线程共用，
    所以连接开 check_same_thread=False + WAL，写冲突交给 SQLite 排队。
    """
    global _checkpointer
    with _lock:
        if _checkpointer is None:
            conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            saver = SqliteSaver(conn)
            saver.setup()          # 建 checkpoints / writes 两张表，幂等
            _checkpointer = saver
        return _checkpointer


def create_store() -> InMemoryStore:
    """创建长期记忆存储器（进程内单例），并预置测试数据"""
    global _store
    with _lock:
        if _store is not None:
            return _store
        store = InMemoryStore()

        # 预置用户偏好（演示长期记忆的使用）
        store.put(
            STORE_NAMESPACE,
            "user_default",          # key = user_id
            {
                "name": "开发者",
                "default_priority": "中",
                "language": "中文",
            },
        )
        _store = store
        return _store


def get_user_prefs(store: InMemoryStore, user_id: str = "user_default") -> dict:
    """从长期记忆中读取用户偏好"""
    item = store.get(STORE_NAMESPACE, user_id)
    return item.value if item else {}
