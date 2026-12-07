"""
=============================================================================
记忆包
=============================================================================
短期记忆：memory.checkpoint —— SqliteSaver，落 data/assistant.db
长期记忆：memory.facts      —— facts 表，抽取 / 合并 / 过期 / 遗忘
自动抽取：memory.pipeline   —— 每轮对话后后台归纳，不阻塞对话

对外的兼容入口保持不变：
    from memory import create_checkpointer, create_store
=============================================================================
"""
from .checkpoint import create_checkpointer, create_store, get_user_prefs
from . import facts
from . import pipeline

__all__ = [
    "create_checkpointer",
    "create_store",
    "get_user_prefs",
    "facts",
    "pipeline",
]
