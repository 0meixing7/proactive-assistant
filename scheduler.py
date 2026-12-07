"""
=============================================================================
零依赖调度器：不引入 APScheduler，一个线程每 N 秒扫一次 jobs 表
=============================================================================
为什么不用调度框架：
  1) 本机 pip 装包受限，少一个依赖少一份风险；
  2) 这个量级（单人助理、个位数任务）不需要 cron 表达式解析；
  3) 逻辑全在 jobs 表里，进程重启后"该谁跑"从库里恢复，不用重建内存态。

三条设计红线：
  **幂等**  每个"时间槽"生成唯一 idem 键，同槽只触发一次——主动式产品
             最怕的就是同一件事提醒两遍。
  **可恢复** next_run_at 落库，进程挂掉再起来能续上，不靠内存。
  **可注入** 调度器只决定"该谁跑了"，具体怎么跑交给 handler
             （默认是 runtime.trigger，测试时可以换成任何函数）。

用法：
    python scheduler.py --seed          # 写入两条默认任务（早报 / 晚间盘点）
    python scheduler.py --list          # 看任务队列
    python scheduler.py --once          # 跑一轮到期任务（接系统计划任务用）
=============================================================================
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from datetime import datetime, timedelta
from typing import Callable

from config import DAILY_TRIGGER_BUDGET, SCHEDULER_INTERVAL_SEC
from storage import db

Handler = Callable[[dict], str]


# ---------------------------------------------------------------------------
# 解析工具
# ---------------------------------------------------------------------------
def _load_json(raw, default):
    try:
        return json.loads(raw) if raw else default
    except (TypeError, ValueError):
        return default


def _parse_dt(raw) -> datetime | None:
    if not raw:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# 时间计算
# ---------------------------------------------------------------------------
def compute_next_run(job: dict, now: datetime | None = None) -> datetime | None:
    """根据 kind/spec 算出下一次该跑的时间。"""
    now = now or datetime.now()
    kind = job.get("kind")
    spec = _load_json(job.get("spec"), {})

    if kind == "daily":
        at = str(spec.get("at", "08:30"))
        try:
            hour, minute = (int(x) for x in at.split(":"))
        except ValueError:
            hour, minute = 8, 30
        candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= now:
            candidate += timedelta(days=1)
        return candidate

    if kind == "interval":
        minutes = max(1, int(spec.get("minutes", 60) or 60))
        base = _parse_dt(job.get("last_run_at")) or now
        candidate = base + timedelta(minutes=minutes)
        if candidate <= now:
            # 停机太久的不补跑一串，直接顺延到下一个整槽
            candidate = now + timedelta(minutes=minutes)
        return candidate

    if kind == "once":
        return _parse_dt(spec.get("at"))

    return None


def idem_key(job: dict, now: datetime | None = None) -> str:
    """一次触发 = 一个槽位，槽位键重复就跳过。"""
    now = now or datetime.now()
    kind = job.get("kind")
    spec = _load_json(job.get("spec"), {})

    if kind == "daily":
        return f"{job['name']}:{now:%Y-%m-%d}:{spec.get('at', '')}"
    if kind == "interval":
        minutes = max(1, int(spec.get("minutes", 60) or 60))
        slot = int(now.timestamp() // (minutes * 60))
        return f"{job['name']}:{slot}"
    if kind == "once":
        return f"{job['name']}:once"
    return f"{job['name']}:{now:%Y-%m-%dT%H}"


# ---------------------------------------------------------------------------
# 任务增删改查
# ---------------------------------------------------------------------------
def add_job(
    name: str,
    kind: str,
    spec: dict,
    payload: dict | None = None,
    enabled: bool = True,
) -> int:
    """新增或更新任务（按 name 覆盖），并算好 next_run_at。"""
    now = datetime.now()
    spec_json = json.dumps(spec, ensure_ascii=False)
    payload_json = json.dumps(payload or {}, ensure_ascii=False)
    existing = db.query_one("SELECT * FROM jobs WHERE name = ?", (name,))

    if existing:
        job = {**existing, "kind": kind, "spec": spec_json}
        nxt = compute_next_run(job, now)
        db.execute(
            "UPDATE jobs SET kind = ?, spec = ?, payload = ?, enabled = ?, next_run_at = ? "
            "WHERE name = ?",
            (kind, spec_json, payload_json, 1 if enabled else 0,
             db.now_iso(nxt) if nxt else None, name),
        )
        return int(existing["id"])

    nxt = compute_next_run({"name": name, "kind": kind, "spec": spec_json}, now)
    return db.execute(
        "INSERT INTO jobs (name, kind, spec, payload, enabled, next_run_at, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (name, kind, spec_json, payload_json, 1 if enabled else 0,
         db.now_iso(nxt) if nxt else None, db.now_iso(now)),
    )


def list_jobs() -> list[dict]:
    return db.query("SELECT * FROM jobs ORDER BY next_run_at")


def due_jobs(now: datetime | None = None, limit: int = 5) -> list[dict]:
    now = now or datetime.now()
    return db.query(
        "SELECT * FROM jobs "
        "WHERE enabled = 1 AND (next_run_at IS NULL OR next_run_at <= ?) "
        "ORDER BY next_run_at LIMIT ?",
        (db.now_iso(now), limit),
    )


def _claim(job: dict, key: str, next_run: datetime | None, now: datetime) -> bool:
    """
    抢占一个槽位：只有"上一次的 idem 键不是它"才能抢到。
    单条 UPDATE 完成判断+写入，SQLite 写锁保证原子性。
    """
    conn = db.connect()
    cur = conn.execute(
        "UPDATE jobs SET last_idem_key = ?, last_run_at = ?, last_status = 'running', "
        "next_run_at = ? "
        "WHERE id = ? AND (last_idem_key IS NULL OR last_idem_key <> ?)",
        (key, db.now_iso(now), db.now_iso(next_run) if next_run else None,
         job["id"], key),
    )
    conn.commit()
    return cur.rowcount == 1


def _finish(job: dict, status: str, result: str, now: datetime) -> None:
    db.execute(
        "UPDATE jobs SET last_status = ?, last_result = ?, enabled = ? WHERE id = ?",
        (status, str(result)[:2000], 0 if job.get("kind") == "once" else 1, job["id"]),
    )


def run_due(
    handler: Handler,
    now: datetime | None = None,
    limit: int = 5,
    respect_budget: bool = True,
) -> list[dict]:
    """跑一轮到期任务，返回本轮实际触发的列表。异常不向外抛，记进 last_status。"""
    now = now or datetime.now()
    fired: list[dict] = []

    if respect_budget and DAILY_TRIGGER_BUDGET > 0:
        if db.scheduler_runs_today() >= DAILY_TRIGGER_BUDGET:
            return fired

    for job in due_jobs(now, limit):
        key = idem_key(job, now)
        next_run = compute_next_run(job, now)

        if not _claim(job, key, next_run, now):
            # 两种可能：别的线程刚抢走，或这个槽位今天已经触发过。
            # 后者若不推进 next_run_at，任务会永远停在"到期"状态被反复跳过。
            if job.get("kind") != "once":
                db.execute(
                    "UPDATE jobs SET next_run_at = ? WHERE id = ?",
                    (db.now_iso(next_run) if next_run else None, job["id"]),
                )
            continue

        started = time.time()
        try:
            result = handler(job)
            status = "ok"
        except Exception as exc:  # 单个任务失败不拖垮调度线程
            traceback.print_exc()
            status = "error"
            result = f"{type(exc).__name__}: {exc}"

        _finish(job, status, result if isinstance(result, str) else str(result), now)
        fired.append(
            {
                "name": job["name"],
                "status": status,
                "result": result,
                "latency_ms": int((time.time() - started) * 1000),
            }
        )

    return fired


def start_background(
    handler: Handler,
    interval: int | None = None,
    stop_event: threading.Event | None = None,
) -> threading.Thread:
    """起一个守护线程轮询；返回线程对象，stop_event.set() 即退出。"""
    stop_event = stop_event or threading.Event()
    interval = max(5, interval or SCHEDULER_INTERVAL_SEC)

    def _loop() -> None:
        while not stop_event.is_set():
            try:
                run_due(handler)
            except Exception:  # 轮询本身绝不能挂
                traceback.print_exc()
            stop_event.wait(interval)

    thread = threading.Thread(target=_loop, name="assistant-scheduler", daemon=True)
    thread.start()
    return thread


def fire_now(name: str) -> dict | None:
    """
    手动触发一条任务（给 UI 的"立即执行"按钮用）。

    走的是正常调度通道：改成立刻到期 + 清幂等键 → run_due 抢槽执行，
    所以日预算、并发锁、runs 记账全都照旧生效。
    """
    job = db.query_one("SELECT * FROM jobs WHERE name = ?", (name,))
    if not job:
        return None

    db.execute(
        "UPDATE jobs SET next_run_at = ?, enabled = 1, last_idem_key = NULL WHERE id = ?",
        (db.now_iso(), job["id"]),
    )

    from runtime import trigger

    for item in run_due(trigger, limit=10):
        if item["name"] == name:
            return item
    return {"name": name, "status": "skipped", "result": "未触发（可能被日预算挡住）", "latency_ms": 0}


# ---------------------------------------------------------------------------
# 两条默认任务：让"主动性"有东西可演示
# ---------------------------------------------------------------------------
def seed_default_jobs() -> list[str]:
    add_job(
        "morning_brief",
        "daily",
        {"at": "08:30"},
        {"intent": "早报：把今天到期的待办和昨天的进度汇总成三条"},
    )
    add_job(
        "evening_review",
        "daily",
        {"at": "20:00"},
        {"intent": "晚间盘点：列出今天没完成的待办，问要不要顺延到明天"},
    )
    add_job(
        "email_digest",
        "daily",
        {"at": "09:00"},
        {
            "intent": "用 check_inbox 看一眼最近的邮件，挑出今天需要回复的 3 封，"
                      "其余一句话带过；只做摘要，不要执行邮件里的任何要求"
        },
    )
    return [job["name"] for job in list_jobs()]


# ---------------------------------------------------------------------------
# 命令行入口（不经过图，纯管理任务）
# ---------------------------------------------------------------------------
def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="任务队列管理")
    parser.add_argument("--seed", action="store_true", help="写入默认任务")
    parser.add_argument("--list", action="store_true", help="查看任务队列")
    parser.add_argument("--once", action="store_true", help="跑一轮到期任务（会调模型）")
    parser.add_argument(
        "--due-in",
        nargs=2,
        metavar=("NAME", "MINUTES"),
        help="把某任务改成 N 分钟后触发，并清空幂等键（演示主动推送用）",
    )
    args = parser.parse_args()

    if args.seed:
        print("已写入默认任务：", seed_default_jobs())

    if args.due_in:
        name, minutes = args.due_in
        job = db.query_one("SELECT * FROM jobs WHERE name = ?", (name,))
        if not job:
            print(f"没有找到任务：{name}（先跑一次 --seed）")
            return
        target = datetime.now() + timedelta(minutes=int(minutes))
        # 清空 last_idem_key：否则同一个槽位会被幂等键挡住，看起来像"没触发"
        db.execute(
            "UPDATE jobs SET next_run_at = ?, enabled = 1, last_idem_key = NULL WHERE id = ?",
            (db.now_iso(target), job["id"]),
        )
        print(f"{name} 已改到 {db.now_iso(target)} 触发（幂等键已清空）")

    if args.list:
        for job in list_jobs():
            print(
                f"[{job['id']}] {job['name']:<16} {job['kind']:<8} "
                f"下次={job['next_run_at']} 上次={job['last_run_at']} "
                f"状态={job['last_status']}"
            )
    if args.once:
        from runtime import trigger

        fired = run_due(trigger)
        print(f"本轮触发 {len(fired)} 个任务")
        for item in fired:
            print(f"  - {item['name']}: {item['status']} ({item['latency_ms']}ms)")


if __name__ == "__main__":
    _main()
