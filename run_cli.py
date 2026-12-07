"""
=============================================================================
个人助理 — CLI 交互式入口（同步流式 + HITL 处理 + 定时主动推送）
=============================================================================
P0-A 改造：状态从内存搬到 SQLite（SqliteSaver），所以全链路改为同步——
SqliteSaver 不支持 async 方法，调度线程也是同步的，统一用 graph.stream()
在 messages 模式下逐 token 输出，效果和 astream_events 一致。

运行：
    cd unified_agent
    python run_cli.py                 # 普通对话
    python run_cli.py --serve         # 同时启动后台调度器（主动推送）
    python run_cli.py --once          # 只跑一轮到期任务（接系统计划任务）

示例对话：
  👤 你：帮我记一下明天交周报，高优先级
  🧠 [路由: todo] → [调用: add_todo]
  🤖 ✅ 已添加任务 #1

  👤 你：删除任务 #1
  🧠 [路由: todo]
  ╔══════════════════════════════════════╗
  ║  ⚠️ 确认删除任务 #1？此操作不可撤销。 ║
  ║  回复 'yes' 确认删除，'no' 取消。    ║
  ╚══════════════════════════════════════╝
  👤 审批：yes
  🤖 🗑️ 已删除任务 #1

输入 'quit' / 'exit' / '退出' / 'q' 结束对话。
=============================================================================
"""
import sys
import io
import time
import threading
import argparse

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from config import DB_PATH, DEFAULT_USER_ID, SCHEDULER_INTERVAL_SEC
from graph import build_graph
from memory import create_checkpointer, create_store
from runtime import record_turn
from scheduler import run_due, start_background

# 流式输出时只打印"回答类"节点，路由 LLM 的 token 不往外吐
ANSWER_NODES = {"chat_node", "assistant_node"}
ROUTE_ICON = {"chat": "💬", "act": "🛠️"}
VERBOSE = False          # --verbose 时把工具原文也打出来，用于核对模型有没有改写结果


def stream_and_collect(graph, input_state, config):
    """
    同步流式输出：messages 模式逐 token 打印，updates 模式拿路由决策和工具调用。

    为什么不用 astream_events：
      SqliteSaver 是同步 checkpointer，不支持 async 方法；调度线程也是同步的，
      全链路统一用 graph.stream() 最省心，效果上一样是逐 token 输出。

    返回: (has_interrupt: bool, interrupt_msgs: list)
    """
    for mode, chunk in graph.stream(
        input_state, config, stream_mode=["messages", "updates"]
    ):
        # ── 逐 token 输出（只打印回答类节点，避免路由 LLM 的 token 噪音）──
        if mode == "messages":
            message, meta = chunk
            node = (meta or {}).get("langgraph_node", "")
            if node not in ANSWER_NODES:
                continue
            content = getattr(message, "content", "")
            if isinstance(content, str) and content:
                print(content, end="", flush=True)

        # ── 节点产出：路由决策 / 工具调用 ──
        elif mode == "updates":
            for node_name, data in (chunk or {}).items():
                if not isinstance(data, dict):
                    continue

                if node_name == "router_node":
                    intent = data.get("intent", "?")
                    print(f"  🧠 [路由: {ROUTE_ICON.get(intent, '❓')} {intent}]")

                for message in data.get("messages") or []:
                    for tool_call in getattr(message, "tool_calls", None) or []:
                        if tool_call.get("name") == "delete_todo":
                            print("\n  ⚠️ [检测到删除请求，等待人类审批...]")
                        else:
                            print(f"\n  🔧 [调用工具: {tool_call.get('name')}]")

                # 工具原文：默认不显示，--verbose 时打出来核对模型有没有改写
                if VERBOSE and node_name == "tool_executor":
                    for message in data.get("messages") or []:
                        if getattr(message, "type", "") == "tool":
                            text = str(getattr(message, "content", "")).replace("\n", " ⏎ ")
                            print(f"  📄 [工具原文] {text[:400]}")

    print()  # 流输出结束后换行

    # 中断以最终状态为准（updates 里的 __interrupt__ 只做提示，不作为判定依据）
    graph_state = graph.get_state(config)
    interrupts = graph_state.interrupts if graph_state else []
    interrupt_msgs = [
        str(getattr(item, "value", item)) for item in interrupts
    ]
    return bool(interrupt_msgs), interrupt_msgs


def parse_args() -> argparse.Namespace:
    """命令行参数：会话 ID、后台推送、跑一轮到期任务。"""
    parser = argparse.ArgumentParser(description="个人助理 CLI（P0-A：状态落盘 + 定时推送）")
    parser.add_argument("--user", default=DEFAULT_USER_ID, help="会话 thread_id，默认 user_default")
    parser.add_argument("--serve", action="store_true", help="后台启动调度器，按 jobs 表主动推送")
    parser.add_argument("--once", action="store_true", help="只跑一轮到期任务后退出（可接系统计划任务）")
    parser.add_argument("--facts", action="store_true", help="列出长期记忆后退出")
    parser.add_argument("--forget", metavar="TOPIC", help="遗忘与该关键词相关的长期记忆后退出")
    parser.add_argument("--verbose", action="store_true", help="显示工具原文（核对模型有没有改写结果）")
    return parser.parse_args()


def main(args: argparse.Namespace | None = None):
    """主循环（全同步：SqliteSaver 不需要事件循环）"""
    global VERBOSE
    args = args or parse_args()
    VERBOSE = bool(getattr(args, "verbose", False))

    # Windows UTF-8 控制台
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding='utf-8', errors='replace')

    # ── 纯本地记忆操作：不编译图、不调模型 ──
    if args.facts or args.forget:
        from memory import facts as facts_store

        if args.forget:
            count = facts_store.forget(args.forget)
            print(f"🧹 已遗忘 {count} 条与「{args.forget}」相关的记忆")
        rows = facts_store.list_facts()
        print(f"🧠 长期记忆（生效中）共 {len(rows)} 条：")
        for row in rows:
            print(
                f"  [{row['id']}] {row['subject']}·{row['predicate']}：{row['value']}"
                f"  (重要度 {row['importance']}, 来源 {row['source']}, 更新 {row['updated_at']})"
            )
        return

    # 初始化记忆模块
    checkpointer = create_checkpointer()
    store = create_store()

    # 构建并编译图
    graph = build_graph(checkpointer=checkpointer, store=store)

    # 固定 thread_id：状态落在 SQLite 里，重启后上下文还在
    thread_id = args.user
    config = {"configurable": {"thread_id": thread_id}}

    # --once：只跑一轮到期任务（适合接 Windows 计划任务 / cron）
    if args.once:
        from runtime import trigger

        fired = run_due(trigger)
        print(f"本轮触发 {len(fired)} 个任务")
        for item in fired:
            print(f"  - {item['name']}: {item['status']} ({item['latency_ms']}ms)")
        return

    # 记忆：先清过期，再起后台抽取线程（不阻塞对话）
    from memory import facts as facts_store, pipeline

    expired = facts_store.expire_facts(thread_id)
    pipeline.start()

    print("=" * 60)
    print("  🤖 个人助理 — 主动式（P0：状态落盘 / 定时触发 / 长期记忆 / 风险审批）")
    print(f"  会话 ID: {thread_id}（重启不丢）")
    print(f"  状态库: {DB_PATH}")
    print(f"  长期记忆: {facts_store.count_active(thread_id)} 条" + (f"（本次清理过期 {expired} 条）" if expired else ""))
    print()
    print("  能力：💬 闲聊 | 🛠️ 执行（待办 / 记忆 / 知识库）")
    print("  特色：状态持久化 | 危险操作审批 | 流式输出 | 定时主动推送")
    print()
    print("  试试：")
    print("    • 帮我记一下明天交周报")
    print("    • 我常驻南京，喜欢喝美式")
    print("    • 忘掉咖啡这件事")
    print("    • 什么是 RAG")
    print("  输入 quit 退出")
    print("=" * 60)
    print()

    # ── 主动推送：调度线程触发后立刻打印，不等用户下一次输入 ──
    if args.serve:
        from runtime import trigger

        print_lock = threading.Lock()

        def _handler(job: dict) -> str:
            name = job.get("name", "?")
            with print_lock:
                print(f"\n  ⏰ [主动触发 · {name}] 处理中...", flush=True)
            text = trigger(job)
            with print_lock:
                print(f"  🔔 [主动提醒 · {name}]\n  {text}\n", flush=True)
            return text

        start_background(_handler)
        print(f"  🔔 主动推送已启动：每 {SCHEDULER_INTERVAL_SEC} 秒检查一次 jobs 表\n")

    while True:
        # 1. 获取用户输入
        try:
            user_input = input("👤 你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见！")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "退出", "q"):
            print("👋 再见！")
            break

        input_state = {"messages": [HumanMessage(content=user_input)]}

        print()

        # 2. 流式处理（graph.stream — 同步逐 token）
        turn_started = time.time()
        try:
            has_interrupt, interrupt_msgs = stream_and_collect(
                graph, input_state, config
            )

            # 3. 如果触发了 HITL，处理审批流程
            if has_interrupt:
                print("  ╔══════════════════════════════════════╗")
                print("  ║  ⚠️  人 类 审 批：删 除 确 认         ║")
                print("  ╚══════════════════════════════════════╝")
                for msg in interrupt_msgs:
                    print(f"  {msg}")

                print()
                approval = input("  👤 审批 (yes/no)：").strip()

                # 恢复图的执行
                print("  ⏳ 正在处理审批结果...\n")
                for event in graph.stream(
                    Command(resume=approval),
                    config,
                    stream_mode="updates",
                ):
                    node = list(event.keys())[0]
                    if node == "__interrupt__":
                        # 如果还有中断，继续处理
                        pass
                    data = event[node]
                    if "messages" in data:
                        for m in data["messages"]:
                            # 只打印模型的话；ToolMessage 是工具回执，不往屏幕上倒
                            if getattr(m, "type", "") == "ai" and getattr(m, "content", ""):
                                print(f"  🤖 {m.content}")

            # 4. 每轮结束把最近几条对话交给后台抽取（不阻塞下一句）
            snapshot = graph.get_state(config)
            recent = list((snapshot.values or {}).get("messages", []))[-4:]
            pipeline.schedule(recent, thread_id)

            # 5. 记账：这一轮谁触发、成功没有、花了多久、多少 token
            record_turn(
                snapshot.values,
                thread_id,
                latency_ms=int((time.time() - turn_started) * 1000),
                status="interrupted" if has_interrupt else "ok",
            )

        except Exception as e:
            print(f"\n  ❌ 出错了：{e}")

        print()  # 对话分隔


if __name__ == "__main__":
    main(parse_args())
