"""
=============================================================================
长期记忆：facts 表（抽取 → 合并 → 冲突消解 → 过期 → 遗忘）
=============================================================================
一条记忆 = (subject, predicate, value)，例如：
    ("用户", "常驻城市", "南京")
    ("用户", "喜欢", "美式咖啡")
    ("周报", "截止时间", "每周五 18:00")

四个动作，对应四个函数：
    add_fact     写入；同 subject+predicate 已存在时按"新值覆盖、旧值归档"处理
    search_facts 检索：中文走 LIKE，纯 ASCII 走 FTS5（中文分词交给 FTS5 不现实）
    expire_facts 清理过期（expires_at < now），由启动时/抽取后触发
    forget       用户说"忘掉 X"时按关键词整条失效

为什么归档而不是删除：
  面试常问"你怎么知道它以前是上海、现在是南京"——is_active=0 的旧行
  就是答案，而且"冲突消解"本身是有价值的可讲点。
=============================================================================
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

from config import DEFAULT_USER_ID, MEMORY_TOP_K
from storage import db


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _like(value: str) -> str:
    """转义 LIKE 通配符，避免用户输入里的 % 变成"匹配一切"。"""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _now() -> datetime:
    return datetime.now()


def _tokens(text: str) -> list[str]:
    """把查询切成词：中文按 2 字滑窗（没有分词器时的土办法），英文按单词。"""
    text = (text or "").strip()
    if not text:
        return []
    words = re.findall(r"[A-Za-z0-9_]+", text)
    cjk = re.findall(r"[\u4e00-\u9fff]+", text)
    for block in cjk:
        if len(block) <= 4:
            words.append(block)
        else:
            words.extend(block[i:i + 2] for i in range(0, len(block) - 1, 2))
    return [w for w in words if w][:8]


# ---------------------------------------------------------------------------
# 写入与合并
# ---------------------------------------------------------------------------
def add_fact(
    subject: str,
    predicate: str,
    value: str,
    importance: float = 0.5,
    ttl_days: int = 0,
    source: str = "manual",
    user_id: str = DEFAULT_USER_ID,
) -> dict:
    """
    写入一条记忆。三种结果：
        created     —— 以前没记过
        touched     —— 记过且值一样，只更新重要度和访问时间
        superseded  —— 记过但值不同，旧值归档、新值生效
    """
    subject = (subject or "用户").strip()[:64]
    predicate = (predicate or "信息").strip()[:64]
    value = (value or "").strip()[:500]
    if not value:
        return {"action": "skipped", "reason": "空值"}

    importance = max(0.0, min(1.0, float(importance or 0.5)))
    now = db.now_iso()
    expires_at = db.now_iso(_now() + timedelta(days=ttl_days)) if ttl_days else None

    existing = db.query_one(
        "SELECT * FROM facts WHERE user_id = ? AND subject = ? AND predicate = ? AND is_active = 1",
        (user_id, subject, predicate),
    )

    if existing:
        if existing["value"] == value:
            db.execute(
                "UPDATE facts SET importance = MAX(importance, ?), last_access = ?, updated_at = ? "
                "WHERE id = ?",
                (importance, now, now, existing["id"]),
            )
            return {"action": "touched", "id": existing["id"], "value": value}

        # 冲突：先归档旧行（唯一索引只允许一条 active），再插入新行
        db.execute(
            "UPDATE facts SET is_active = 0, last_access = ?, updated_at = ? WHERE id = ?",
            (now, now, existing["id"]),
        )
        action = "superseded"
    else:
        action = "created"

    fact_id = db.execute(
        "INSERT INTO facts (user_id, subject, predicate, value, importance, source, "
        "created_at, updated_at, expires_at, last_access, is_active) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
        (user_id, subject, predicate, value, importance, source, now, now, expires_at, now),
    )
    return {"action": action, "id": fact_id, "value": value, "old": existing["value"] if existing else None}


def touch(fact_id: int) -> None:
    """记一次访问，用于后续按"常用程度"排序（当前仅记录，不参与打分）。"""
    db.execute("UPDATE facts SET last_access = ? WHERE id = ?", (db.now_iso(), fact_id))


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------
def list_facts(limit: int = 50, user_id: str = DEFAULT_USER_ID) -> list[dict]:
    return db.query(
        "SELECT * FROM facts WHERE user_id = ? AND is_active = 1 "
        "ORDER BY importance DESC, updated_at DESC LIMIT ?",
        (user_id, limit),
    )


def search_facts(query: str, top_k: int = MEMORY_TOP_K, user_id: str = DEFAULT_USER_ID) -> list[dict]:
    """
    关键词检索。中文没有分词器，统一用 LIKE 兜底（查询先切成词）；
    facts_fts 表已经建好并自动同步，等接入 jieba 之类的分词器再切过去。
    """
    tokens = _tokens(query)
    if not tokens:
        return list_facts(top_k, user_id)

    where = " OR ".join("(subject LIKE ? ESCAPE '\\' OR predicate LIKE ? ESCAPE '\\' "
                        "OR value LIKE ? ESCAPE '\\')" for _ in tokens)
    params: list = [user_id]
    for token in tokens:
        like = f"%{_like(token)}%"
        params.extend([like, like, like])

    rows = db.query(
        f"SELECT * FROM facts WHERE user_id = ? AND is_active = 1 AND ({where}) "
        "ORDER BY importance DESC, updated_at DESC LIMIT ?",
        tuple(params) + (top_k,),
    )
    return rows


def render_for_prompt(user_id: str = DEFAULT_USER_ID, top_k: int = MEMORY_TOP_K, max_chars: int = 600) -> str:
    """把最相关的几条记忆拼成一段可直接塞进 system prompt 的文本。"""
    rows = list_facts(top_k, user_id)
    if not rows:
        return ""

    lines = []
    used = 0
    for row in rows:
        line = f"- {row['subject']}·{row['predicate']}：{row['value']}"
        if used + len(line) > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def count_active(user_id: str = DEFAULT_USER_ID) -> int:
    row = db.query_one(
        "SELECT COUNT(*) AS n FROM facts WHERE user_id = ? AND is_active = 1", (user_id,)
    )
    return int(row["n"]) if row else 0


# ---------------------------------------------------------------------------
# 过期与遗忘
# ---------------------------------------------------------------------------
def expire_facts(user_id: str | None = None) -> int:
    """把 expires_at 已过的记忆置为失效，返回条数。"""
    now = db.now_iso()
    if user_id:
        return db.execute(
            "UPDATE facts SET is_active = 0, updated_at = ? "
            "WHERE is_active = 1 AND expires_at IS NOT NULL AND expires_at < ? AND user_id = ?",
            (now, now, user_id),
        )
    return db.execute(
        "UPDATE facts SET is_active = 0, updated_at = ? "
        "WHERE is_active = 1 AND expires_at IS NOT NULL AND expires_at < ?",
        (now, now),
    )


def forget(topic: str, user_id: str = DEFAULT_USER_ID) -> int:
    """
    遗忘：把 subject / predicate / value 里含该关键词的记忆全部失效。
    这是"用户说不记得我抽烟"必须真的查不到的那条路径。
    """
    tokens = _tokens(topic) or [topic]
    where = " OR ".join("(subject LIKE ? ESCAPE '\\' OR predicate LIKE ? ESCAPE '\\' "
                        "OR value LIKE ? ESCAPE '\\')" for _ in tokens)
    params: list = [db.now_iso(), user_id]
    for token in tokens:
        like = f"%{_like(token)}%"
        params.extend([like, like, like])
    return db.execute(
        f"UPDATE facts SET is_active = 0, updated_at = ? "
        f"WHERE is_active = 1 AND user_id = ? AND ({where})",
        tuple(params),
    )


def delete_fact(fact_id: int, user_id: str = DEFAULT_USER_ID) -> bool:
    """
    按 id 删除单条记忆（给 Web 面板的"删掉这条"按钮用）。
    走失效而不是物理删除：留历史，但不再注入 prompt、不再被检索。
    """
    return db.execute(
        "UPDATE facts SET is_active = 0, updated_at = ? "
        "WHERE id = ? AND user_id = ? AND is_active = 1",
        (db.now_iso(), int(fact_id), user_id),
    ) > 0
