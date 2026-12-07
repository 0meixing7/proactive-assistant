"""
=============================================================================
记忆流水线：每轮对话结束后，后台线程把值得记的抽出来入库
=============================================================================
三条原则：
  1. **不阻塞**：抽取出在独立线程里跑，用户下一句不用等它；
  2. **不污染**：抽取失败只打印一行警告，不影响主对话与主流程；
  3. **有上限**：队列满了直接丢弃，宁可少记，不把内存撑爆。

用法：
    from memory import pipeline
    pipeline.start()                       # 进程启动时调一次
    pipeline.schedule(messages, user_id)   # 每轮对话后调一次
=============================================================================
"""
from __future__ import annotations

import queue
import threading
import time
import traceback

from config import (
    DEFAULT_USER_ID,
    EXTRACT_COOLDOWN_SEC,
    EXTRACT_MIN_INTERVAL_SEC,
    MEMORY_EXTRACT_ENABLED,
)

from . import facts as facts_store
from .extract import extract_facts

_queue: "queue.Queue[dict]" = queue.Queue(maxsize=100)
_worker: threading.Thread | None = None
_lock = threading.Lock()
_processed = 0
_last_run_at = 0.0
_cooldown_until = 0.0


# ---------------------------------------------------------------------------
# 对话 → 纯文本
# ---------------------------------------------------------------------------
def format_messages(messages) -> str:
    """把 LangChain 消息列表压成"用户：… / 助手：…"的纯文本，供抽取模型阅读。"""
    role_names = {"human": "用户", "ai": "助手", "tool": "工具", "system": "系统"}
    lines: list[str] = []

    for message in messages:
        role = getattr(message, "type", "")
        content = getattr(message, "content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        content = str(content or "").strip()
        if not content:
            continue
        lines.append(f"{role_names.get(role, role)}：{content[:800]}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 入队
# ---------------------------------------------------------------------------
def _already_remembered(messages) -> bool:
    """
    这一轮已经显式调过 remember 工具，就不必再抽一遍：
    省一次模型调用，也省掉一次和主流程抢额度的机会。
    """
    for message in messages:
        for tool_call in getattr(message, "tool_calls", None) or []:
            if tool_call.get("name") == "remember":
                return True
    return False


def schedule(messages, user_id: str = DEFAULT_USER_ID) -> bool:
    """把一轮对话排进抽取队列；开关关闭、冷却中、已显式记住、队列满时返回 False。"""
    if not MEMORY_EXTRACT_ENABLED:
        return False
    if time.time() < _cooldown_until:      # 刚被限流过，先安静一会儿
        return False

    messages = list(messages)
    if _already_remembered(messages):
        return False

    conversation = format_messages(messages)
    if len(conversation) < 12:      # 太短不值得花一次模型调用
        return False

    start()                         # 懒启动，调用方不用关心线程生命周期
    try:
        _queue.put_nowait({"conversation": conversation, "user_id": user_id})
        return True
    except queue.Full:
        return False


def cooldown_remaining() -> int:
    """还剩多少秒冷却（0 表示正常）。"""
    return max(0, int(_cooldown_until - time.time()))


# ---------------------------------------------------------------------------
# 工作线程
# ---------------------------------------------------------------------------
def _run_once(item: dict) -> int:
    """抽一轮并入库，返回写入条数；被限流就进入冷却。"""
    global _cooldown_until

    parsed, outcome = extract_facts(item["conversation"])

    if outcome == "rate_limited":
        _cooldown_until = time.time() + EXTRACT_COOLDOWN_SEC
        print(f"  ⏸️ [记忆抽取冷却 {int(EXTRACT_COOLDOWN_SEC)}s：接口限流，先不打扰]")
        return 0

    written = 0
    for fact in parsed:
        result = facts_store.add_fact(
            subject=fact["subject"],
            predicate=fact["predicate"],
            value=fact["value"],
            importance=fact["importance"],
            ttl_days=fact["ttl_days"],
            source="extract",
            user_id=item["user_id"],
        )
        if result.get("action") in ("created", "superseded"):
            written += 1
    return written


def _loop() -> None:
    global _processed, _last_run_at
    while True:
        item = _queue.get()
        try:
            # 两次抽取之间留出最小间隔：免费额度下 QPM 很低，连着几轮很容易 429
            gap = EXTRACT_MIN_INTERVAL_SEC - (time.time() - _last_run_at)
            if gap > 0:
                time.sleep(gap)
            _last_run_at = time.time()

            _run_once(item)
            _processed += 1
            facts_store.expire_facts(item["user_id"])
        except Exception:
            traceback.print_exc()
        finally:
            _queue.task_done()


def start() -> None:
    """启动后台线程（幂等）。"""
    global _worker
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_loop, name="memory-pipeline", daemon=True)
            _worker.start()


def stop() -> None:
    """等待队列清空（测试用）。"""
    _queue.join()


def pending() -> int:
    return _queue.qsize()


def processed() -> int:
    return _processed
