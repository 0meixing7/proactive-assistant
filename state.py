"""
=============================================================================
统一 Agent 状态定义 (LangGraph State)
=============================================================================
State 是图的"血液"，每个节点接收 State，返回部分更新的 State。
messages 字段使用 add_messages 自动累加，各节点只需返回新消息即可。
=============================================================================
"""
from typing import TypedDict, Annotated, Sequence, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class UnifiedAgentState(TypedDict):
    """统一智能体的全局状态

    每个节点可以读取全部字段，但通常只更新部分字段：
      - router_node    → 只写 intent
      - chat_node      → 只写 messages
      - todo_agent_node → 只写 messages（含 tool_calls）
      - knowledge_agent_node → 只写 messages（含 tool_calls）
      - 工具执行节点    → 只写 messages（含 ToolMessage）
    """
    # 对话历史（add_messages reducer: 新消息自动追加，不会覆盖旧消息）
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # 路由器分类结果："chat" | "todo" | "knowledge"
    intent: str

    # ↓↓↓ 以下字段用于 Human-in-the-Loop（删除确认）↓↓↓
    # 待确认删除的任务 ID（仅在 delete_todo 触发时使用）
    pending_delete_todo_id: Optional[int]

    # 用户审批结果：True=确认删除，False=取消，None=尚未决策
    delete_confirmed: Optional[bool]
