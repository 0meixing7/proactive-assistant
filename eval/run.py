"""
=============================================================================
评测集跑分：记忆 / 任务 / 主动触发 三组，共 40 条
=============================================================================
为什么要有这个文件：
  "能打"的项目不是功能多，而是**说得出数字、讲得清口径**。
  这里的三组口径都是可复现的，跑完直接出表格贴进 README / 简历。

口径（重要，别改着改着就失真）：
  memory    从一句用户输入里抽事实，期望值出现在某条 value 里算过；
            标注 expect_empty 的（寒暄、无关提问）抽到任何一条都算错。
  task      走真实图，看这一轮有没有调用期望的工具；
            expect_tools 含 "none" 的，要求一次工具都不调（闲聊路径）。
  proactive 手动触发一条 job，输出里出现期望关键词算过。
            ⚠️ 这只能衡量"该触发时有没有产出可用内容"，
            **衡量不了"误报率"**——那需要在真实时间线上统计打扰次数。

用法：
    python eval/run.py --dry-run              # 只校验数据集，不花 token
    python eval/run.py --category memory      # 只跑一组
    python eval/run.py --limit 5              # 每组只跑 5 条
    python eval/run.py --sleep 3              # 每条之间歇 3 秒（免费额度建议 5）

产出：
    eval/results_<时间戳>.md   —— 汇总表 + 失败明细
    eval/results_<时间戳>.jsonl—— 逐条原始结果
=============================================================================
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset.jsonl"

# 用 `python eval/run.py` 跑时，sys.path[0] 是 eval/，必须把项目根加回来
PROJECT_ROOT = BASE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CATEGORIES = ("memory", "task", "proactive")


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------
def load_cases(category: str = "all", limit: int = 0, ids: str = "") -> list[dict]:
    if not DATASET.exists():
        raise FileNotFoundError(f"数据集不存在：{DATASET}")

    cases: list[dict] = []
    for line in DATASET.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cases.append(json.loads(line))

    if category != "all":
        cases = [case for case in cases if case["category"] == category]

    if ids:
        wanted = {item.strip() for item in ids.split(",") if item.strip()}
        cases = [case for case in cases if case["id"] in wanted]

    if limit:
        grouped: dict[str, list[dict]] = {name: [] for name in CATEGORIES}
        for case in cases:
            grouped[case["category"]].append(case)
        cases = [item for name in CATEGORIES for item in grouped[name][:limit]]

    return cases


# ---------------------------------------------------------------------------
# 三类判分
# ---------------------------------------------------------------------------
def eval_memory(case: dict) -> dict:
    from config import EXTRACT_MODEL
    from memory.extract import extract_facts

    facts, outcome = extract_facts(case["input"])

    # 限流时不能算"通过"也不能算"失败"：必须抛出去交给重试逻辑，
    # 否则 expect_empty 的用例会因为我们抽不到东西而"假通过"。
    # 报错里带上模型名，否则用户根本不知道是哪个模型额度没了。
    if outcome == "rate_limited":
        raise RuntimeError(f"rate_limited 429（EXTRACT_MODEL={EXTRACT_MODEL} 额度/频率受限）")

    values = [fact["value"] for fact in facts]

    if case.get("expect_empty"):
        ok = outcome == "ok" and len(facts) == 0
        return {"ok": ok, "detail": f"outcome={outcome}, 抽到 {len(facts)} 条 {values}"}

    targets = case.get("expect_values") or []
    if case.get("expect_all"):
        # 难例：一句多事实，要求每个期望值都出现（any 会放过"只抽到一半"的情况）
        ok = bool(targets) and all(
            any(target in value for value in values) for target in targets
        )
    else:
        ok = any(any(target in value for value in values) for target in targets)
    return {"ok": ok, "detail": f"outcome={outcome}, 抽到 {values}"}


def eval_task(case: dict) -> dict:
    from langchain_core.messages import HumanMessage

    from runtime import get_app

    app = get_app()
    config = {"configurable": {"thread_id": f"eval_{case['id']}"}}
    state = app.invoke(
        {"messages": [HumanMessage(content=case["input"])]}, config
    )

    calls: list[str] = []
    for message in state.get("messages", []) or []:
        for tool_call in getattr(message, "tool_calls", None) or []:
            calls.append(tool_call["name"])

    expected = case.get("expect_tools") or []
    interrupted = "__interrupt__" in state

    # "none" 表示"不调工具也算对"，可以和具体工具并列（如 t09：查或不查都合理）
    allowed = [name for name in expected if name != "none"]
    ok = (len(calls) == 0 and "none" in expected) or any(
        name in calls for name in allowed
    )

    detail = f"调用: {calls or '无'}" + (" [触发审批中断]" if interrupted else "")
    return {"ok": ok, "detail": detail}


def eval_proactive(case: dict) -> dict:
    from runtime import trigger

    job = {
        "name": case["name"],
        "kind": "manual",
        "payload": json.dumps(case.get("payload") or {}, ensure_ascii=False),
    }
    started = time.time()
    try:
        output = trigger(job)
    except Exception as exc:
        return {"ok": False, "detail": f"触发失败: {type(exc).__name__}: {exc}"}

    elapsed = int(time.time() - started)
    keywords = case.get("keywords") or []
    ok = any(word in output for word in keywords)
    return {"ok": ok, "detail": f"{elapsed}s, 输出: {output[:80]!r}"}


RUNNERS = {"memory": eval_memory, "task": eval_task, "proactive": eval_proactive}


# ---------------------------------------------------------------------------
# 跑分
# ---------------------------------------------------------------------------
def run_case(case: dict, retries: int = 1) -> dict:
    runner = RUNNERS[case["category"]]
    for attempt in range(retries + 1):
        try:
            result = runner(case)
            return {"case": case, **result, "error": None, "skipped": False}
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            rate_limited = "429" in text or "rate_limited" in text or "RateLimit" in text
            if rate_limited and attempt < retries:
                wait = 20 * (attempt + 1)
                print(f"    ⏳ 限流，{wait}s 后重试 ({attempt + 1}/{retries})")
                time.sleep(wait)
                continue
            if rate_limited:
                # 限流不是"模型答错"，不能算进通过率
                return {
                    "case": case,
                    "ok": False,
                    "detail": f"跳过（{text[:120]}）",
                    "error": text[:200],
                    "skipped": True,
                }
            traceback.print_exc()
            return {"case": case, "ok": False, "detail": text[:200],
                    "error": text[:200], "skipped": False}
    return {"case": case, "ok": False, "detail": "重试耗尽", "error": "retries exhausted",
            "skipped": True}


def summarize(results: list[dict]) -> dict:
    """通过率只统计有效用例：被限流跳过的条目不能算失败，也不能算通过。"""
    summary: dict[str, dict] = {}
    for name in CATEGORIES:
        rows = [row for row in results
                if row["case"]["category"] == name and not row.get("skipped")]
        skipped = sum(1 for row in results
                      if row["case"]["category"] == name and row.get("skipped"))
        if not rows and not skipped:
            continue
        passed = sum(1 for row in rows if row["ok"])
        summary[name] = {
            "passed": passed,
            "total": len(rows),
            # 分母为 0 时不能显示 0%：那会被误读成"全错"
            "rate": (passed / len(rows)) if rows else None,
            "skipped": skipped,
        }
    return summary


def hard_stats(results: list[dict]) -> dict:
    """难例单独统计：常规题全过不难，难例才是真实水平。"""
    rows = [row for row in results if row["case"].get("hard")]
    valid = [row for row in rows if not row.get("skipped")]
    return {
        "passed": sum(1 for row in valid if row["ok"]),
        "total": len(valid),
        "skipped": len(rows) - len(valid),
    }


def write_report(results: list[dict], summary: dict) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = BASE / f"results_{stamp}.md"
    jsonl_path = BASE / f"results_{stamp}.jsonl"

    lines = [
        "# 评测结果",
        "",
        f"- 时间：{datetime.now():%Y-%m-%d %H:%M}",
        f"- 数据：{DATASET.name}（{len(results)} 条）",
        "",
        "## 汇总",
        "",
        "| 组 | 通过 | 有效总数 | 通过率 | 跳过(限流) |",
        "|---|---|---|---|---|",
    ]
    for name, item in summary.items():
        rate_text = f"{item['rate']:.0%}" if item["rate"] is not None else "—（全部跳过）"
        lines.append(
            f"| {name} | {item['passed']} | {item['total']} | {rate_text} | "
            f"{item['skipped']} |"
        )

    total_passed = sum(item["passed"] for item in summary.values())
    total_cases = sum(item["total"] for item in summary.values())
    total_skipped = sum(item["skipped"] for item in summary.values())
    if total_cases:
        lines.append(f"| **合计** | **{total_passed}** | **{total_cases}** | "
                     f"**{total_passed / total_cases:.0%}** | {total_skipped} |")
    elif total_skipped:
        lines.append(f"| **合计** | — | 0 | —（全部跳过） | {total_skipped} |")

    lines += ["", "## 失败明细", ""]
    failures = [row for row in results if not row["ok"] and not row.get("skipped")]
    if not failures:
        lines.append("无。")
    for row in failures:
        case = row["case"]
        lines.append(f"- **{case['id']}** ({case['category']}) `{case.get('input') or case.get('name')}`")
        lines.append(f"  - 实际：{row['detail']}")

    skipped = [row for row in results if row.get("skipped")]
    if skipped:
        lines += ["", "## 跳过（限流，不计入通过率）", ""]
        for row in skipped:
            case = row["case"]
            lines.append(f"- {case['id']}：{row['detail']}")

    hard = hard_stats(results)
    if hard["total"] or hard["skipped"]:
        lines += [
            "",
            "## 难例（hard=true）",
            "",
            f"- 通过 {hard['passed']}/{hard['total']}"
            + (f"，跳过 {hard['skipped']}" if hard["skipped"] else ""),
        ]

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="40 条评测集跑分")
    parser.add_argument("--category", choices=("all",) + CATEGORIES, default="all")
    parser.add_argument("--limit", type=int, default=0, help="每组最多跑几条（0=全部）")
    parser.add_argument("--ids", default="", help="只跑指定 id，逗号分隔（如 p04,p05）")
    parser.add_argument("--sleep", type=float, default=3.0, help="每条之间的间隔秒数")
    parser.add_argument("--retries", type=int, default=1, help="限流重试次数")
    parser.add_argument("--dry-run", action="store_true", help="只校验数据集，不调用模型")
    args = parser.parse_args()

    cases = load_cases(args.category, args.limit, args.ids)
    print(f"载入 {len(cases)} 条用例：{args.category}" + (f" ids={args.ids}" if args.ids else ""))

    if args.dry_run:
        counts: dict[str, int] = {}
        for case in cases:
            counts[case["category"]] = counts.get(case["category"], 0) + 1
            assert case["id"] and case["category"] in CATEGORIES, case
            if case["category"] == "memory":
                assert "expect_values" in case or case.get("expect_empty"), case
            elif case["category"] == "task":
                assert case.get("expect_tools"), case
            else:
                assert case.get("name") and case.get("keywords"), case
        print("数据集校验通过：", counts)
        return

    results: list[dict] = []
    for index, case in enumerate(cases, 1):
        print(f"[{index}/{len(cases)}] {case['id']} {case['category']} ...", end=" ", flush=True)
        result = run_case(case, retries=args.retries)
        results.append(result)
        if result.get("skipped"):
            print(f"⏭️ 跳过（{result['detail'][:40]}）")
        else:
            print("✅" if result["ok"] else f"❌ {result['detail'][:60]}")
        if index < len(cases) and args.sleep:
            time.sleep(args.sleep)

    summary = summarize(results)
    print("\n===== 汇总 =====")
    for name, item in summary.items():
        rate_text = f"{item['rate']:.0%}" if item["rate"] is not None else "—（全部跳过）"
        print(f"  {name:<10} {item['passed']}/{item['total']}  {rate_text}"
              f"（跳过 {item['skipped']}）")

    hard = hard_stats(results)
    if hard["total"] or hard["skipped"]:
        print(f"  难例(hard)  {hard['passed']}/{hard['total']}"
              + (f"（跳过 {hard['skipped']}）" if hard["skipped"] else ""))

    report_path = write_report(results, summary)
    print(f"\n报告：{report_path}")


if __name__ == "__main__":
    main()
