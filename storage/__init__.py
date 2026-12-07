"""
本地持久化层（SQLite）。

对外只暴露 db 模块：
    from storage import db
    db.execute("...")
"""
from storage import db  # noqa: F401

__all__ = ["db"]
