"""
=============================================================================
运行观测：把 runs 表变成一份能看、能讲、能贴进简历的报表
=============================================================================
为什么单独做这个：
  "主动式助理"最难自证的两件事是——它到底跑没跑、跑一次花多少。
  每次运行都写进 runs 表（谁触发、成功没有、耗时多少），这里只负责汇总。

用法：
    python stats.py                  # 最近 7 天概览 + 任务队列
    python stats.py --days 1         # 只看今天
    python stats.py --runs 20        # 再列最近 20 条明细
    python stats.py --json           # 输出 JSON（给别的脚本用）
=============================================================================
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta

from storage import db


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = int(round((pct / 100) * (len(ordered) - 1)))
    return ordered[max(0, min(len(ordered) - 1, index))]


def build_report(days: int = 7) -> dict:
    since = db.now_iso(datetime.now() - timedelta(days=days))
    rows = db.query("SELECT * FROM runs WHERE created_at >= ? ORDER BY id", (since,))

    latencies = [int(row["latency_ms"] or 0) for row in rows]
    by_trigger = Counter(row["trigger_type"] for row in rows)
    by_day = Counter(row["created_at"][:10] for row in rows)
    by_status = Counter(row["status"] for row in rows)
    # 只有 error 算失败；interrupted 是"等你审批"，不是出错
    failures = [row for row in rows if row["status"] == "error"]
    jobs = db.query(
        "SELECT name, kind, next_run_at, last_run_at, last_status FROM jobs "
        "ORDER BY next_run_at"
    )

    try:
        from memory import facts as facts_store

        fact_count = facts_store.count_active()
    except Exception:  # 统计不该因为记忆模块失败而挂掉
        fact_count = -1

    return {
        "window_days": days,
        "since": since,
        "total_runs": len(rows),
        "by_trigger": dict(by_trigger),
        "by_day": dict(sorted(by_day.items())),
        "status": dict(Counter(row["status"] for row in rows)),
        "failure_count": len(failures),
        "latency_ms": {
            "avg": int(sum(latencies) / len(latencies)) if latencies else 0,
            "p95": _percentile(latencies, 95),
            "max": max(latencies) if latencies else 0,
        },
        "tokens": {
            "in": sum(int(row["tokens_in"] or 0) for row in rows),
            "out": sum(int(row["tokens_out"] or 0) for row in rows),
        },
        "jobs": jobs,
        "facts_active": fact_count,
        "recent_failures": [
            {k: row[k] for k in ("created_at", "trigger_type", "job_name", "status", "error")}
            for row in failures[-5:]
        ],
    }


def print_report(report: dict) -> None:
    tokens = report["tokens"]
    token_text = (
        f"{tokens['in']} in / {tokens['out']} out"
        if (tokens["in"] or tokens["out"])
        else "未采集（runtime 只记了耗时）"
    )

    print("=" * 62)
    print(f"  运行概览 · 最近 {report['window_days']} 天（自 {report['since']}）")
    print("=" * 62)
    print(f"  总运行次数   : {report['total_runs']}")
    print(f"  按触发来源   : {report['by_trigger'] or '—'}")
    print(f"  状态分布     : {report['status'] or '—'}")
    print(f"  延迟         : 平均 {report['latency_ms']['avg']} ms / "
          f"P95 {report['latency_ms']['p95']} ms / 最大 {report['latency_ms']['max']} ms")
    print(f"  token        : {token_text}")
    if report["facts_active"] >= 0:
        print(f"  长期记忆     : {report['facts_active']} 条生效")
    if report["by_day"]:
        print(f"  每日分布     : {report['by_day']}")

    print()
    print("  任务队列")
    if not report["jobs"]:
        print("    （空，先跑 python scheduler.py --seed）")
    for job in report["jobs"]:
        print(f"    - {job['name']:<16} {job['kind']:<9} 下次={job['next_run_at']} "
              f"上次={job['last_run_at']} 状态={job['last_status']}")

    print()
    interrupted = report["status"].get("interrupted", 0)
    print(f"  失败 {report['failure_count']} 次 · 待审批中断 {interrupted} 次")
    for item in report["recent_failures"]:
        print(f"    ! {item['created_at']} {item['trigger_type']}/{item['job_name']} "
              f"{item['status']}: {(item['error'] or '')[:80]}")


def print_runs(limit: int) -> None:
    rows = db.query("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,))
    print()
    print(f"  最近 {len(rows)} 条运行明细")
    for row in rows:
        print(f"    [{row['id']:>4}] {row['created_at']} {row['trigger_type']:<9} "
              f"{row['status']:<8} {row['latency_ms']:>6}ms  "
              f"job={row['job_name'] or '-'} err={(row['error'] or '')[:40]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="运行观测报表")
    parser.add_argument("--days", type=int, default=7, help="统计窗口天数，默认 7")
    parser.add_argument("--runs", type=int, default=0, help="额外列出最近 N 条明细")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()

    report = build_report(args.days)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return

    print_report(report)
    if args.runs:
        print_runs(args.runs)


if __name__ == "__main__":
    main()
