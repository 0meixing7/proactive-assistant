"""
=============================================================================
记忆抽取：从一轮对话里归纳"值得长期记住的事实"
=============================================================================
为什么用另一个模型、另一段 prompt：
  主对话关心"这轮怎么答"，抽取关心"哪条信息以后还有用"，目标不同。
  混在一个 prompt 里，模型会为了回答而忘记记录。

约束：
  - 只抽关于用户本人的稳定信息、偏好、进行中的事、明确约定；
  - 一次性闲聊、情绪、助手自己的话都不抽；
  - 输出严格 JSON 数组，解析失败就当没抽到（宁可漏记，不要脏写）。
=============================================================================
"""
from __future__ import annotations

import json
import re
import time

from langchain_core.messages import HumanMessage, SystemMessage

from config import (
    EXTRACT_MAX_RETRIES,
    EXTRACT_MODEL,
    EXTRACT_RETRY_BASE_SEC,
    FACT_MIN_IMPORTANCE,
    LLM_API_KEY,
    LLM_BASE_URL,
)

EXTRACT_PROMPT = """你是长期记忆抽取器。

任务：从下面这段对话里，抽取关于【用户本人】的、**以后仍然有用**的事实。

只抽这四类：
1. 稳定属性：常驻城市、职业、作息、常用设备
2. 偏好：喜欢/讨厌的东西、口味、风格
3. 正在进行的事：项目、截止日期、计划（带时间就抽）
4. 明确的约定：用户要求你以后怎么做

不要抽：
- 一次性的寒暄、情绪、临时起意
- 助手自己说的话
- 已经过去的时间点

只输出 JSON 数组，不要任何解释文字；没有可抽的就输出 []。
每个元素形如：
{"subject": "用户", "predicate": "常驻城市", "value": "南京", "importance": 0.8, "ttl_days": 0}

字段说明：
- subject：主体，默认"用户"
- predicate：简短属性名，不超过 12 字
- value：具体内容，不超过 60 字
- importance：0~1，越稳定越重要越高
- ttl_days：有明确时效的填天数（如"下周出差"填 10），长期有效填 0

最多 5 条。"""


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
def parse_facts(raw: str) -> list[dict]:
    """把模型输出解析成规范化的记忆条目；解析不了就返回空列表。"""
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()

    match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not match:
        return []

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []

    results: list[dict] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        value = str(item.get("value", "")).strip()
        if not value:
            continue

        try:
            importance = float(item.get("importance", 0.5))
        except (TypeError, ValueError):
            importance = 0.5
        if importance < FACT_MIN_IMPORTANCE:
            continue

        try:
            ttl_days = int(item.get("ttl_days", 0) or 0)
        except (TypeError, ValueError):
            ttl_days = 0

        results.append(
            {
                "subject": str(item.get("subject", "用户")).strip()[:64] or "用户",
                "predicate": str(item.get("predicate", "信息")).strip()[:64] or "信息",
                "value": value[:500],
                "importance": max(0.0, min(1.0, importance)),
                "ttl_days": max(0, ttl_days),
            }
        )

    return results[:5]


# ---------------------------------------------------------------------------
# 抽取
# ---------------------------------------------------------------------------
def _is_rate_limit(exc: Exception) -> bool:
    """识别限流：DashScope 返回 429 / limit_requests，OpenAI SDK 抛 RateLimitError。"""
    text = str(exc)
    return (
        "429" in text
        or "RateLimit" in type(exc).__name__
        or "limit_requests" in text
        or "rate limit" in text.lower()
    )


def extract_facts(conversation: str) -> tuple[list[dict], str]:
    """
    调用抽取模型，返回 (记忆条目, 结局)。

    结局取值：
        ok           抽到或确认没有可抽的
        empty        对话太短
        rate_limited 被限流（调用方据此进入冷却，别再每轮都撞）
        error        其他失败

    抽取是"锦上添花"，任何异常都不该让用户看见报错——
    主对话已经答完了，这里失败最多是少记一条。
    """
    if not (conversation or "").strip():
        return [], "empty"

    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=EXTRACT_MODEL,
            base_url=LLM_BASE_URL,
            api_key=LLM_API_KEY,
            temperature=0.0,
        )
    except Exception as exc:
        print(f"  ⚠️ [记忆抽取跳过] 初始化失败: {type(exc).__name__}")
        return [], "error"

    for attempt in range(EXTRACT_MAX_RETRIES + 1):
        try:
            response = llm.invoke(
                [
                    SystemMessage(content=EXTRACT_PROMPT),
                    HumanMessage(content=conversation[:4000]),
                ]
            )
            return parse_facts(getattr(response, "content", "") or ""), "ok"
        except Exception as exc:
            if _is_rate_limit(exc):
                if attempt < EXTRACT_MAX_RETRIES:
                    time.sleep(EXTRACT_RETRY_BASE_SEC * (attempt + 1))
                    continue
                # 限流到重试上限就静默收手，由调用方决定冷却多久
                return [], "rate_limited"

            print(f"  ⚠️ [记忆抽取跳过] {type(exc).__name__}（不影响对话）")
            return [], "error"

    return [], "error"
