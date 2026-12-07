"""
=============================================================================
统一工具集 —— 7 个工具 = TODO x5 + 知识库检索 x1 + 用户偏好 x1
=============================================================================
合并自 todo_agent/tools.py 和 rag_agent/tools.py，新增偏好工具。
Agent 通过 bind_tools() 将这些工具绑定到 LLM，实现 ReAct 循环。

LangGraph 知识点：
  - @tool 装饰器：定义可被 LLM 调用的工具
  - InjectedState：工具可读取图状态（inject_user_prefs）
  - InMemoryStore：工具可读写长期记忆
=============================================================================
"""
import json
import os
from datetime import datetime
from typing import Annotated

from langchain_core.tools import tool, InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.config import get_store

from config import (
    TODOS_FILE, DATA_DIR,
    EMBEDDING_MODEL,
    CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME,
    TOP_K, STORE_NAMESPACE,
)
from state import UnifiedAgentState

# ============================================================================
# 第一部分：底层数据操作（TODO JSON 持久化）
# ============================================================================

def _load_todos() -> list[dict]:
    """从 JSON 文件加载所有任务"""
    if not os.path.exists(TODOS_FILE):
        return []
    with open(TODOS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_todos(todos: list[dict]) -> None:
    """将任务列表保存到 JSON 文件"""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(TODOS_FILE, "w", encoding="utf-8") as f:
        json.dump(todos, f, ensure_ascii=False, indent=2)


def _generate_id(todos: list[dict]) -> int:
    """生成新任务 ID"""
    if not todos:
        return 1
    return max(t["id"] for t in todos) + 1


# ============================================================================
# 第二部分：TODO 管理工具（x5）
# ============================================================================

@tool(description="添加新的待办任务。参数: title(标题,必填), description(描述,可选), priority(优先级:高/中/低,可选,默认'中')")
def add_todo(title: str, description: str = "", priority: str = "中") -> str:
    """添加一条新任务到待办列表"""
    todos = _load_todos()
    if priority not in ["高", "中", "低"]:
        priority = "中"
    new_todo = {
        "id": _generate_id(todos),
        "title": title,
        "description": description if description else "",
        "priority": priority,
        "done": False,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    todos.append(new_todo)
    _save_todos(todos)
    return f"✅ 已添加任务 #{new_todo['id']}：【{priority}优先级】{title}"


@tool(description="查看当前所有待办任务，不需要参数。可以用 show_done=True 显示已完成的任务。")
def list_todos(show_done: bool = False) -> str:
    """列出所有任务"""
    todos = _load_todos()
    if not todos:
        return "📭 当前没有任何任务，快去添加一个吧！"

    priority_order = {"高": 0, "中": 1, "低": 2}
    sorted_todos = sorted(todos, key=lambda t: (t["done"], priority_order.get(t["priority"], 1)))

    lines = []
    for t in sorted_todos:
        if t["done"] and not show_done:
            continue
        status = "✅" if t["done"] else "⬜"
        desc = f" — {t['description']}" if t["description"] else ""
        lines.append(f"  {status} #{t['id']} [{t['priority']}] {t['title']}{desc}  ({t['created_at']})")

    if not lines:
        return "📭 所有任务都已完成！"
    header = "📋 待办任务列表：\n" if not show_done else "📋 全部任务列表：\n"
    return header + "\n".join(lines)


@tool(description="标记某个任务为已完成。参数: todo_id(任务编号,必填)")
def complete_todo(todo_id: int) -> str:
    """将指定 ID 的任务标记为已完成"""
    todos = _load_todos()
    for t in todos:
        if t["id"] == todo_id:
            if t["done"]:
                return f"⚠️ 任务 #{todo_id}【{t['title']}】已经是完成状态。"
            t["done"] = True
            _save_todos(todos)
            return f"🎉 任务 #{todo_id}【{t['title']}】已标记为完成！"
    return f"❌ 未找到任务 #{todo_id}，请用 list_todos 确认任务编号。"


@tool(description="删除某个任务。参数: todo_id(任务编号,必填)。⚠️ 此操作会触发人类审批流程，需要用户确认后才真正删除。")
def delete_todo(
    todo_id: int,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> str:
    """
    请求删除指定 ID 的任务。

    ⚠️ 重要设计说明：
    此函数体是"死代码"——ToolNode 永远不会执行它。
    原因：graph.py 的 todo_should_continue() 检测到 delete_todo 调用时，
    会绕过 todo_tool_executor (ToolNode)，直接路由到 human_approval_node。
    human_approval_node 使用 interrupt() 暂停 + 手动执行 _load_todos/_save_todos。

    此函数仅提供 schema（参数定义）供 LLM 识别 delete_todo 工具的存在。
    """
    todos = _load_todos()
    for t in todos:
        if t["id"] == todo_id:
            return (
                f"⏳ 删除请求已提交：任务 #{todo_id}【{t['title']}】\n"
                f"系统正在等待人类审批确认..."
            )
    return f"❌ 未找到任务 #{todo_id}，请用 list_todos 确认任务编号。"


@tool(description="按关键词搜索任务。参数: keyword(搜索关键词,必填)")
def search_todos(keyword: str) -> str:
    """在标题和描述中搜索关键词"""
    todos = _load_todos()
    results = [
        t for t in todos
        if keyword.lower() in t["title"].lower()
        or keyword.lower() in t.get("description", "").lower()
    ]
    if not results:
        return f"🔍 没有找到包含「{keyword}」的任务。"
    lines = [f"🔍 搜索「{keyword}」的结果（共 {len(results)} 条）："]
    for t in results:
        status = "✅" if t["done"] else "⬜"
        desc = f" — {t['description']}" if t["description"] else ""
        lines.append(f"  {status} #{t['id']} [{t['priority']}] {t['title']}{desc}")
    return "\n".join(lines)


# ============================================================================
# 第三部分：知识库检索工具（x1）
# ============================================================================

# Chroma 懒加载实例
_vector_store = None


def _get_vector_store():
    """懒加载 Chroma 向量库（首次调用时连接）"""
    global _vector_store
    if _vector_store is None:
        from langchain_community.embeddings import DashScopeEmbeddings
        from langchain_chroma import Chroma
        embeddings = DashScopeEmbeddings(model=EMBEDDING_MODEL)
        _vector_store = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )
    return _vector_store


@tool(description="在本地知识库中检索相关文档内容。参数: query(搜索查询,必填)。当需要回答用户关于Python、编程、AI Agent等专业问题时使用。")
def search_knowledge_base(query: str) -> str:
    """在知识库中执行语义检索，返回最相关的文档片段"""
    try:
        vector_store = _get_vector_store()
        docs = vector_store.similarity_search(query, k=TOP_K)

        if not docs:
            return "🔍 知识库中没有找到相关内容。请尝试换一种问法。"

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "未知来源")
            source_name = source.split("/")[-1] if "/" in source else source.split("\\")[-1]
            results.append(f"【文档块 {i}】来源: {source_name}\n{doc.page_content}")

        return "\n\n---\n\n".join(results)

    except Exception as e:
        return f"❌ 检索失败：{str(e)}。请告知用户知识库暂不可用。"


# ============================================================================
# 第四部分：用户偏好工具（x1）—— 演示 InjectedState + InMemoryStore
# ============================================================================

@tool(description="获取当前用户的偏好设置（如默认优先级）。不需要参数。")
def get_user_prefs(
    state: Annotated[UnifiedAgentState, InjectedState],
) -> str:
    """
    读取用户偏好（演示 InjectedState + InMemoryStore 的用法）

    InjectedState：LangGraph 自动把当前 State 注入参数
    get_store()：读取长期记忆，可跨对话持久化
    """
    store = get_store()
    user_id = state.get("intent", "user_default")  # 示例：用 intent 字段做演示
    item = store.get(STORE_NAMESPACE, user_id)
    if item:
        prefs = item.value
        return (
            f"👤 用户偏好设置：\n"
            f"  - 昵称：{prefs.get('name', '未知')}\n"
            f"  - 默认优先级：{prefs.get('default_priority', '中')}\n"
            f"  - 偏好语言：{prefs.get('language', '中文')}"
        )
    return "👤 暂无用户偏好设置。"


# ============================================================================
# 第五部分：长期记忆工具（x3）—— remember / recall / forget
# ============================================================================

@tool(description=(
    "记住一条关于用户的长期事实。"
    "subject 是主体（通常填'用户'），predicate 是属性名（如'常驻城市'、'喜欢'），"
    "value 是具体内容；importance 0~1 越稳定越高，ttl_days 有明确时效才填天数。"
))
def remember(
    subject: str,
    predicate: str,
    value: str,
    importance: float = 0.6,
    ttl_days: int = 0,
) -> str:
    """把一条事实写进 facts 表；同 subject+predicate 已存在时按"新值覆盖、旧值归档"处理。"""
    from memory import facts as facts_store

    result = facts_store.add_fact(
        subject=subject,
        predicate=predicate,
        value=value,
        importance=importance,
        ttl_days=int(ttl_days or 0),
        source="tool",
    )
    action = result.get("action")
    if action == "created":
        return f"✅ 记住了：{subject}·{predicate} = {value}"
    if action == "touched":
        return f"✅ 已强化这条记忆：{subject}·{predicate} = {value}"
    if action == "superseded":
        return f"🔄 已更新：{subject}·{predicate} 从「{result.get('old')}」改为「{value}」（旧值已归档）"
    return "⚠️ 这条没有写入（内容为空或格式不对）"


@tool(description="检索关于用户的长期记忆，传入关键词，返回匹配的事实条目。")
def recall(query: str) -> str:
    """按关键词检索 facts 表；与知识库检索（文档）是两回事。"""
    from memory import facts as facts_store

    rows = facts_store.search_facts(query)
    if not rows:
        return f"🤷 没有找到和「{query}」相关的记忆。"
    for row in rows:
        facts_store.touch(row["id"])
    lines = [f"- {row['subject']}·{row['predicate']}：{row['value']}" for row in rows]
    return "🧠 找到这些记忆：\n" + "\n".join(lines)


@tool(description="遗忘与关键词相关的长期记忆。用户说'忘掉/别记这个/删除记忆'时使用。")
def forget(topic: str) -> str:
    """把匹配到的记忆全部置为失效（保留历史行，但不再注入 prompt、不再被检索）。"""
    from memory import facts as facts_store

    count = facts_store.forget(topic)
    if count:
        return f"🧹 已遗忘 {count} 条与「{topic}」相关的记忆。"
    return f"🤷 没有找到与「{topic}」相关的记忆。"


# ============================================================================
# 第六部分：外部数据源工具（x1）—— check_inbox
# ============================================================================

@tool(description=(
    "查看最近收到的邮件（只读，只取标题/发件人/时间，不读正文）。"
    "用户问'有什么邮件/今天有什么要处理'时使用。"
))
def check_inbox(limit: int = 5) -> str:
    """读收件箱邮件头；未配置邮箱时明确告知，而不是编造邮件。"""
    from sources import email_imap

    if not email_imap.is_configured():
        return "📪 还没有配置邮箱（.env 里填 IMAP_HOST / IMAP_USER / IMAP_PASSWORD），先告诉我别的吧。"

    try:
        mails = email_imap.fetch_recent(limit=limit)
    except Exception as exc:
        return f"❌ 读取邮箱失败：{type(exc).__name__}（不影响其他功能）"

    digest = email_imap.format_digest(mails)
    # 这句是给模型看的硬约束：邮件摘要最容易被改写/编造，把口径写死
    return digest + "\n（以上为工具原文，回答时逐条引用，不要合并、改写或补充条目）"


# ============================================================================
# 第七部分：工具分组（供图节点使用）
# ============================================================================

# TODO 工具集（给 todo_agent_node 使用）
TODO_TOOLS = [add_todo, list_todos, complete_todo, delete_todo, search_todos]

# 知识库工具集（给 knowledge_agent_node 使用）
KNOWLEDGE_TOOLS = [search_knowledge_base]

# 长期记忆工具集（给 todo_agent_node 一起绑定：写记忆/查记忆/忘记忆）
MEMORY_TOOLS = [remember, recall, forget]

# 外部数据源工具（只读）
SOURCE_TOOLS = [check_inbox]

# 全部工具（给 router_node 的意图分类参考）
ALL_TOOLS = TODO_TOOLS + KNOWLEDGE_TOOLS + MEMORY_TOOLS + SOURCE_TOOLS + [get_user_prefs]


# ============================================================================
# 第八部分：工具风险分级（HITL 审批的依据）
# ============================================================================
# read   —— 只读，随时可跑
# write  —— 有副作用但可撤销/影响可控（加任务、改状态、写记忆）
# danger —— 不可撤销或影响面大（删任务、忘记忆），必须人工确认
#
# 默认从严：表里没有的工具按 danger 处理，宁可多问一次。
TOOL_RISK = {
    "list_todos": "read",
    "search_todos": "read",
    "recall": "read",
    "search_knowledge_base": "read",
    "get_user_prefs": "read",
    "check_inbox": "read",
    "add_todo": "write",
    "complete_todo": "write",
    "remember": "write",
    "delete_todo": "danger",
    "forget": "danger",
}

DANGER_TOOLS = {name for name, risk in TOOL_RISK.items() if risk == "danger"}


def tool_risk(name: str) -> str:
    """查工具风险等级；未知工具默认按 danger 处理（fail closed）。"""
    return TOOL_RISK.get(name, "danger")
