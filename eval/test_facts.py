"""
=============================================================================
记忆层单元测试（不调用任何模型，不碰真实数据）
=============================================================================
为什么单独写这个：
  eval/ 里那 45 条测的是"模型抽得准不准"，而"冲突归档、过期、遗忘"
  这些逻辑根本不需要模型——用固定输入直接断言就行，跑一次 0.2 秒。

  这不是重复劳动：m19「我搬到上海了」只验证了模型抽到"上海"，
  并没有验证旧值被归档。归档逻辑在这里测。

运行：
    python eval/test_facts.py
=============================================================================
"""
import os
import sys
import tempfile

# 必须在 import config 之前改库路径，否则会连到真实 assistant.db
TEST_DB = os.path.join(tempfile.gettempdir(), "assistant_facts_test.db")
if os.path.exists(TEST_DB):
    os.remove(TEST_DB)
os.environ["ASSISTANT_DB"] = TEST_DB

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from datetime import datetime, timedelta  # noqa: E402

from memory import facts  # noqa: E402
from storage import db  # noqa: E402


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "✅" if condition else "❌"
    print(f"  {status} {name}" + (f"  ({detail})" if detail else ""))
    if not condition:
        raise AssertionError(name)


def active_rows(predicate: str) -> list[dict]:
    return [row for row in facts.list_facts(limit=100) if row["predicate"] == predicate]


def main() -> int:
    print(f"测试库：{TEST_DB}")

    # 1. 新建
    result = facts.add_fact("用户", "常驻城市", "南京", importance=0.8)
    check("新建记忆 → created", result["action"] == "created", str(result["action"]))
    check("生效记忆有 1 条", len(active_rows("常驻城市")) == 1)

    # 2. 重复写同一个值 → touched，不新增行
    result = facts.add_fact("用户", "常驻城市", "南京", importance=0.9)
    check("重复值 → touched", result["action"] == "touched", str(result["action"]))
    check("没有产生重复行", len(active_rows("常驻城市")) == 1)

    # 3. 冲突：换成上海 → superseded，旧行归档、新行生效
    result = facts.add_fact("用户", "常驻城市", "上海", importance=0.8)
    check("冲突值 → superseded", result["action"] == "superseded", str(result["action"]))
    active = active_rows("常驻城市")
    check("生效记忆只有 1 条（唯一索引）", len(active) == 1)
    check("生效的是上海", active[0]["value"] == "上海", active[0]["value"])

    archived = db.query(
        "SELECT * FROM facts WHERE predicate = ? AND is_active = 0", ("常驻城市",)
    )
    check("旧值南京被归档", any(row["value"] == "南京" for row in archived),
          f"归档 {len(archived)} 条")

    # 4. 过期：把 expires_at 改成过去，expire_facts 后应失效
    facts.add_fact("用户", "临时事项", "明天取快递", ttl_days=1)
    db.execute(
        "UPDATE facts SET expires_at = ? WHERE predicate = ?",
        (db.now_iso(datetime.now() - timedelta(days=1)), "临时事项"),
    )
    expired = facts.expire_facts()
    check("过期清理命中 ≥1 条", expired >= 1, f"expired={expired}")
    check("过期后不再生效", len(active_rows("临时事项")) == 0)

    # 5. 遗忘：按关键词整条失效
    facts.add_fact("用户", "喜欢", "美式咖啡")
    count = facts.forget("咖啡")
    check("遗忘命中 ≥1 条", count >= 1, f"count={count}")
    check("遗忘后查不到", len(active_rows("喜欢")) == 0)

    # 6. 按 id 删除（Web 面板按钮用）
    fact_id = facts.add_fact("用户", "常用编辑器", "VS Code")["id"]
    check("delete_fact 返回 True", facts.delete_fact(fact_id) is True)
    check("删除后不再生效", len(active_rows("常用编辑器")) == 0)

    # 7. 检索：中文 LIKE 兜底
    facts.add_fact("用户", "常驻城市", "南京")
    hits = facts.search_facts("南京")
    check("关键词检索能命中", any("南京" in row["value"] for row in hits),
          f"命中 {len(hits)} 条")

    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
