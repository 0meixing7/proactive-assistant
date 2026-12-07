"""
=============================================================================
个人助理 — Streamlit 控制台（对话 / 记忆 / 任务 / 运行 四块）
=============================================================================
启动：
    cd unified_agent
    streamlit run ui_streamlit.py

设计要点：
  1. 图从 runtime.get_app() 取单例，和 CLI / 调度器共用同一份 CheckPoint 与 facts；
  2. 记忆面板可以直接删条目——"用户说不记得的事必须真能删"是产品底线；
  3. 任务面板能手动触发一条 job，走的是正常调度通道（幂等/日预算照旧）；
  4. 运行面板读 runs 表，回答"它到底跑没跑、花多久"。
=============================================================================
"""
import os
import sys
import uuid

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from config import DB_PATH, DEFAULT_USER_ID, SCHEDULER_INTERVAL_SEC
from memory import facts as facts_store
from runtime import get_app, record_turn
from scheduler import fire_now, list_jobs
from storage import db

st.set_page_config(page_title="个人助理", page_icon="🤖", layout="wide")

# ==================== 会话状态 ====================
if "thread_id" not in st.session_state:
    st.session_state.thread_id = DEFAULT_USER_ID
if "display_messages" not in st.session_state:
    st.session_state.display_messages = []
if "pending_hitl" not in st.session_state:
    st.session_state.pending_hitl = False
    st.session_state.hitl_msg = ""

graph = get_app()
config = {"configurable": {"thread_id": st.session_state.thread_id}}


# ==================== 小工具 ====================
def render_new_messages(events) -> tuple[str, str, str]:
    """消费 graph.stream 的事件，返回 (回复文本, 路由信息, 工具信息)。"""
    reply, route_info, tool_info = "", "", ""
    route_icons = {"chat": "💬", "act": "🛠️"}

    for event in events:
        if not event:
            continue
        node = list(event.keys())[0]
        data = event[node] if isinstance(event[node], dict) else {}

        if node == "router_node":
            intent = data.get("intent", "?")
            route_info = f"{route_icons.get(intent, '')} 路由: {intent}"

        for message in data.get("messages", []) or []:
            if isinstance(message, ToolMessage):
                tool_info = f"🔧 工具返回: {str(message.content)[:60]}"
            elif isinstance(message, AIMessage):
                calls = getattr(message, "tool_calls", None)
                if calls:
                    tool_info = "🔧 调用: " + ", ".join(call["name"] for call in calls)
                    if message.content:
                        reply += str(message.content) + "\n"
                elif message.content:
                    reply += str(message.content)
    return reply, route_info, tool_info


def run_turn(user_input: str) -> None:
    """一轮完整对话：流式执行 → 处理中断 → 记账 → 记忆抽取。"""
    st.session_state.display_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("_思考中..._")
        reply, route_info, tool_info = render_new_messages(
            graph.stream({"messages": [HumanMessage(content=user_input)]}, config, stream_mode="updates")
        )

        state = graph.get_state(config)
        interrupts = state.interrupts if state else []
        if interrupts:
            st.session_state.pending_hitl = True
            st.session_state.hitl_msg = "\n".join(
                str(getattr(item, "value", item)) for item in interrupts
            )
            placeholder.markdown("⏸️ 等待审批...")
            st.rerun()

        placeholder.markdown(reply.strip() or "_（无文字回复，可能是工具操作已完成）_")
        meta = " | ".join(part for part in [route_info, tool_info] if part)
        if meta:
            st.caption(meta)

    if reply.strip():
        st.session_state.display_messages.append(
            {"role": "assistant", "content": reply.strip(), "route": route_info}
        )

    # 记账 + 记忆抽取（与 CLI 保持一致）
    recent = list((state.values or {}).get("messages", []))[-4:] if state else []
    from memory import pipeline

    pipeline.schedule(recent, st.session_state.thread_id)
    record_turn(state.values if state else {}, st.session_state.thread_id, latency_ms=0)


def resume_hitl(approval: str) -> None:
    """用户点了确认/取消后恢复图。"""
    for event in graph.stream(Command(resume=approval), config, stream_mode="updates"):
        reply, _, _ = render_new_messages([event])
        if reply.strip():
            st.session_state.display_messages.append(
                {"role": "assistant", "content": reply.strip()}
            )
    st.session_state.pending_hitl = False
    st.rerun()


# ==================== 侧边栏 ====================
with st.sidebar:
    st.header("⚙️ 会话")
    st.session_state.thread_id = st.text_input("thread_id", st.session_state.thread_id)
    st.caption(f"状态库：`{DB_PATH}`")
    st.caption(f"长期记忆：{facts_store.count_active(st.session_state.thread_id)} 条")
    st.caption(f"调度间隔：{SCHEDULER_INTERVAL_SEC}s")

    if st.button("🔄 新建会话", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())[:8]
        st.session_state.display_messages = []
        st.session_state.pending_hitl = False
        st.rerun()

    st.divider()
    st.caption("🏷️ StateGraph · SqliteSaver · facts 记忆 · HITL · 定时触发 · IMAP 只读")


# ==================== 主体：四个页签 ====================
st.title("🤖 个人助理")
st.caption("对话 / 记忆 / 定时任务 / 运行观测 —— 同一份状态，四个入口")

tab_chat, tab_memory, tab_jobs, tab_runs = st.tabs(
    ["💬 对话", "🧠 记忆", "⏰ 任务", "📊 运行"]
)

# ---------- 对话 ----------
with tab_chat:
    for message in st.session_state.display_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("route"):
                st.caption(message["route"])

    if st.session_state.pending_hitl:
        st.warning(f"⚠️ 需要你确认：\n\n{st.session_state.hitl_msg}")
        col_yes, col_no = st.columns(2)
        if col_yes.button("✅ 确认执行", type="primary", use_container_width=True):
            with st.spinner("执行中..."):
                resume_hitl("yes")
        if col_no.button("❌ 取消", use_container_width=True):
            with st.spinner("取消中..."):
                resume_hitl("no")
        st.info("先处理上面的审批，再继续对话。")
    else:
        if user_input := st.chat_input("输入消息（闲聊 / 待办 / 记忆 / 查邮件 / 知识库）..."):
            run_turn(user_input)

# ---------- 记忆 ----------
with tab_memory:
    st.subheader("长期记忆（facts 表）")
    st.caption("只展示生效中的条目；删除是失效而非物理删除，历史仍可追溯。")

    rows = facts_store.list_facts(user_id=st.session_state.thread_id)
    if not rows:
        st.info("还没有记忆。随便聊几句带个人信息的，或者用 `--facts` 看命令行版本。")
    else:
        st.dataframe(
            [
                {
                    "id": row["id"],
                    "主体": row["subject"],
                    "属性": row["predicate"],
                    "内容": row["value"],
                    "重要度": row["importance"],
                    "来源": row["source"],
                    "更新": row["updated_at"],
                }
                for row in rows
            ],
            use_container_width=True,
            hide_index=True,
        )

        col_a, col_b = st.columns([2, 1])
        with col_a:
            target = st.selectbox(
                "选择要删除的记忆",
                options=[row["id"] for row in rows],
                format_func=lambda fid: next(
                    f"[{fid}] {r['subject']}·{r['predicate']}：{r['value']}"
                    for r in rows if r["id"] == fid
                ),
            )
        with col_b:
            st.write("")
            if st.button("🗑️ 删除这条", type="primary", use_container_width=True):
                if facts_store.delete_fact(int(target), st.session_state.thread_id):
                    st.success(f"已删除记忆 #{target}")
                    st.rerun()

        with st.form("forget_form"):
            topic = st.text_input("按关键词遗忘（比如：咖啡）")
            submitted = st.form_submit_button("🧹 遗忘相关记忆")
            if submitted and topic.strip():
                count = facts_store.forget(topic.strip(), st.session_state.thread_id)
                st.success(f"已遗忘 {count} 条与「{topic}」相关的记忆")

# ---------- 任务 ----------
with tab_jobs:
    st.subheader("定时任务（jobs 表）")
    st.caption("到点后由后台调度器触发，走同一张图；手动触发也走同一条通道。")

    jobs = list_jobs()
    if not jobs:
        st.info("还没有任务。先跑 `python scheduler.py --seed` 写入三条默认任务。")
    else:
        st.dataframe(
            [
                {
                    "任务": job["name"],
                    "类型": job["kind"],
                    "下次触发": job["next_run_at"],
                    "上次触发": job["last_run_at"],
                    "状态": job["last_status"],
                    "上次结果": (job["last_result"] or "")[:60],
                }
                for job in jobs
            ],
            use_container_width=True,
            hide_index=True,
        )

        picked = st.selectbox("选择要立即触发的任务", [job["name"] for job in jobs])
        if st.button("⚡ 立即触发", use_container_width=True):
            with st.spinner(f"正在执行 {picked} ..."):
                result = fire_now(picked)
            if result:
                st.success(f"{result['name']}：{result['status']}（{result['latency_ms']}ms）")
                st.caption(str(result.get("result", ""))[:400])

# ---------- 运行 ----------
with tab_runs:
    st.subheader("运行观测（runs 表）")
    from stats import build_report, print_runs  # noqa: F401  (print_runs 只给 CLI 用)

    days = st.slider("统计窗口（天）", 1, 30, 7)
    report = build_report(days)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("运行次数", report["total_runs"])
    col2.metric("平均延迟", f"{report['latency_ms']['avg']} ms")
    col3.metric("P95 延迟", f"{report['latency_ms']['p95']} ms")
    col4.metric("今日主动触发", db.scheduler_runs_today())

    st.caption(f"触发来源：{report['by_trigger']} ｜ 状态：{report['status']} ｜ "
               f"token：{report['tokens']['in']} in / {report['tokens']['out']} out")

    runs = db.query("SELECT * FROM runs ORDER BY id DESC LIMIT 30")
    st.dataframe(
        [
            {
                "时间": run["created_at"],
                "来源": run["trigger_type"],
                "任务": run["job_name"],
                "状态": run["status"],
                "耗时ms": run["latency_ms"],
                "错误": (run["error"] or "")[:50],
            }
            for run in runs
        ],
        use_container_width=True,
        hide_index=True,
    )
