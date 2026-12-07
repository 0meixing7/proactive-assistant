"""
=============================================================================
运行时粘合层：把"用户说话"和"定时触发"两种入口接到同一张 LangGraph 图上
=============================================================================
graph.py 一行不改——这里只负责三件事：

  1. 单例编译图：checkpointer 用落盘的 SqliteSaver，全进程共用；
  2. 触发消息：把 jobs 表的 payload 翻译成一条 HumanMessage 送进图里；
  3. 记账：每次运行写 runs 表（来源、状态、耗时、错误），可审计、可统计。

串行化：单人助理场景下，CLI 线程和调度线程可能同时 invoke。
用一把进程内锁串成队列，避免并发写同一个 thread 的 checkpoint
（真要并发再多用户，该换 Postgres checkpointer + 按 thread 加锁）。
=============================================================================
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any

from langchain_core.messages import HumanMessage

from config import DEFAULT_USER_ID
from storage import db

_app = None
_app_lock = threading.Lock()
_invoke_lock = threading.Lock()


# ---------------------------------------------------------------------------
# 图的编译与配置
# ---------------------------------------------------------------------------
def get_app():
    """进程内单例：checkpointer / store 只建一次。"""
    global _app
    with _app_lock:
        if _app is None:
            # 延迟导入：不调模型的管理命令（scheduler --list）不需要 API Key
            from graph import build_graph
            from memory import create_checkpointer, create_store

            _app = build_graph(
                checkpointer=create_checkpointer(),
                store=create_store(),
            )
        return _app


def thread_config(user_id: str | None = None) -> dict:
    """所有入口默认共用同一个 thread_id：同一条会话线。"""
    return {"configurable": {"thread_id": user_id or DEFAULT_USER_ID}}


# ---------------------------------------------------------------------------
# 触发消息
# ---------------------------------------------------------------------------
def build_trigger_text(job: dict) -> str:
    """把一条 job 翻译成给 Agent 的普通用户消息（带上"这是系统触发"的标记）。"""
    try:
        payload = json.loads(job.get("payload") or "{}")
    except (TypeError, ValueError):
        payload = {}

    intent = payload.get("intent") or payload.get("prompt") or "根据任务名判断该提醒什么"
    return (
        "【系统定时触发，非用户输入】\n"
        f"任务名：{job.get('name')}\n"
        f"要求：{intent}\n"
        "请直接产出要给用户看的内容，不要复述这条系统消息。\n"
        "如果这一步涉及写操作（增删数据、对外发送），先向我确认。"
    )


def _last_ai_text(state: Any) -> str:
    """从图返回的 state 里取最后一条 AI 文本。"""
    messages = (state or {}).get("messages") or []
    for message in reversed(messages):
        if getattr(message, "type", "") != "ai":
            continue
        content = getattr(message, "content", "")
        if isinstance(content, list):  # 分段/多模态内容
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        if content:
            return str(content)
    return ""


def _interrupt_text(state: Any) -> str:
    interrupts = (state or {}).get("__interrupt__") or []
    parts = []
    for item in interrupts:
        value = getattr(item, "value", item)
        parts.append(str(value))
    return "\n".join(parts)


def _last_turn_tokens(messages) -> tuple[int, int]:
    """
    取最后一轮 AI 消息的 token 用量。

    不能把整段历史累加：state 里带着前几轮的消息，累加会把上一轮的
    消耗重复算到这一轮里，报表就失真了。
    """
    for message in reversed(messages or []):
        if getattr(message, "type", "") == "ai":
            meta = getattr(message, "usage_metadata", None) or {}
            return int(meta.get("input_tokens") or 0), int(meta.get("output_tokens") or 0)
    return 0, 0


def record_turn(
    state: Any,
    thread_id: str,
    trigger_type: str = "user",
    job_name: str | None = None,
    status: str = "ok",
    latency_ms: int = 0,
    error: str | None = None,
) -> None:
    """把一次对话写进 runs 表（供 stats.py 汇总）。"""
    tokens_in, tokens_out = _last_turn_tokens((state or {}).get("messages") or [])
    db.record_run(
        run_id=uuid.uuid4().hex[:12],
        thread_id=thread_id,
        trigger_type=trigger_type,
        job_name=job_name,
        status=status,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=latency_ms,
        error=error,
    )


# ---------------------------------------------------------------------------
# 两种入口
# ---------------------------------------------------------------------------
def trigger(job: dict) -> str:
    """定时任务入口：同步跑一轮，返回给用户看的文本。"""
    app = get_app()
    run_id = uuid.uuid4().hex[:12]
    started = time.time()
    text = build_trigger_text(job)

    try:
        with _invoke_lock:
            state = app.invoke(
                {"messages": [HumanMessage(content=text)]},
                thread_config(),
            )
    except Exception as exc:
        db.record_run(
            run_id=run_id,
            thread_id=DEFAULT_USER_ID,
            trigger_type="scheduler",
            job_name=job.get("name"),
            status="error",
            latency_ms=int((time.time() - started) * 1000),
            error=f"{type(exc).__name__}: {exc}"[:500],
        )
        raise

    latency_ms = int((time.time() - started) * 1000)
    tokens_in, tokens_out = _last_turn_tokens((state or {}).get("messages") or [])

    if _interrupt_text(state):
        reply = _interrupt_text(state)
        db.record_run(
            run_id=run_id, thread_id=DEFAULT_USER_ID, trigger_type="scheduler",
            job_name=job.get("name"), status="interrupted", latency_ms=latency_ms,
            tokens_in=tokens_in, tokens_out=tokens_out,
        )
        return f"[需要你确认] {reply}"

    reply = _last_ai_text(state)
    db.record_run(
        run_id=run_id, thread_id=DEFAULT_USER_ID, trigger_type="scheduler",
        job_name=job.get("name"), status="ok", latency_ms=latency_ms,
        tokens_in=tokens_in, tokens_out=tokens_out,
    )
    return reply


def ask(text: str, user_id: str | None = None) -> str:
    """一次性问答（给脚本/测试用；CLI 仍走 run_cli 的流式实现）。"""
    app = get_app()
    started = time.time()
    run_id = uuid.uuid4().hex[:12]
    with _invoke_lock:
        state = app.invoke({"messages": [HumanMessage(content=text)]}, thread_config(user_id))
    latency_ms = int((time.time() - started) * 1000)
    reply = _interrupt_text(state) or _last_ai_text(state)
    db.record_run(
        run_id=run_id, thread_id=user_id or DEFAULT_USER_ID, trigger_type="user",
        status="interrupted" if _interrupt_text(state) else "ok", latency_ms=latency_ms,
    )
    return reply
