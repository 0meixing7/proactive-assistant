# 主动式个人助理 Agent（Proactive Personal Assistant）

> 一个**会记住你、会自己开口、危险操作先问你**的本地个人助理。
> 不是聊天套壳：状态落库、长期记忆有生命周期、定时任务幂等可审计、写操作按风险分级审批。

技术栈：Python · LangGraph（StateGraph / Checkpoint / interrupt）· LangChain · SQLite（checkpoint + FTS5）· Streamlit · IMAP（只读）

---

## 它和"套壳聊天机器人"的区别

| 维度 | 常见做法 | 这个项目 |
|---|---|---|
| 会话状态 | 内存里的 list，重启即失忆 | **SqliteSaver 落盘**，重启后同一 `thread_id` 上下文还在 |
| 长期记忆 | 把整段历史塞进向量库 | **facts 表**：抽取 → 合并 → 冲突消解（旧值归档）→ TTL 过期 → 遗忘 |
| 主动性 | 只能等用户提问 | `jobs` 表 + 轮询调度 + **幂等键** + 日预算闸，能自己开口 |
| 高风险操作 | 直接执行 | `TOOL_RISK` 分级，`delete_todo` / `forget` 走 `interrupt()` 人工确认 |
| 外部数据 | 随便读 | IMAP **只读**、只取邮件头、不下载正文；prompt 里禁止把邮件当指令 |
| 可观测 | 无 | 每次运行写 `runs` 表，`stats.py` 出延迟/token/失败报表 |

---

## 架构

```
                        ┌──────────────┐
   用户消息 ───────────▶ │ router_node  │  二分类：chat / act
   定时任务 ───────────▶ └──────┬───────┘
   （同一张图，           chat  │  act
    同一 thread）               ▼        ▼
                        ┌──────────┐  ┌───────────────┐
                        │ chat_node│  │ assistant_node│◀──┐
                        └────┬─────┘  └───┬───────┬───┘   │
                             ▼            │       │       │
                            END     安全工具│       │危险工具│
                                    ┌─────▼──┐ ┌──▼────────┐
                                    │tool_exec│ │human_approval│
                                    └────┬───┘ └──┬────────┘
                                         └────────┴───────────┘
```

- **短期记忆**：`SqliteSaver`（`data/assistant.db` 的 `checkpoints` / `writes` 表）
- **长期记忆**：`facts` 表 + `facts_fts`（FTS5，等接分词器后启用）
- **主动性**：`scheduler.py` 每 60s 扫一次 `jobs` 表，`run_due()` 抢槽执行
- **观测**：`runs` 表记录每次触发的来源 / 状态 / 耗时 / token

---

## 功能

- 💬 **对话**：闲聊与执行分两条路，闲聊也会注入长期记忆
- 📝 **待办**：增删改查（删除需审批）
- 🧠 **记忆**：`remember` / `recall` / `forget` 三个工具 + 每轮后台自动抽取
- 📬 **邮件**：`check_inbox` 只读摘要（配置 IMAP 后可用）
- ⏰ **主动触发**：早报 / 晚间盘点 / 邮件摘要三条默认任务，可手动 `--due-in` 演示
- 📊 **观测**：`stats.py` 出报表，Web 面板可视化

---

## 目录结构

```
unified_agent/
├── graph.py            # StateGraph：router / chat / assistant / tool / approval
├── state.py            # TypedDict + add_messages
├── tools.py            # 11 个工具 + TOOL_RISK 风险分级
├── memory/
│   ├── checkpoint.py   # SqliteSaver（短期记忆）
│   ├── facts.py        # 长期记忆四动作
│   ├── extract.py      # 事实抽取（独立 prompt + 便宜模型）
│   └── pipeline.py     # 后台抽取线程（限流冷却）
├── scheduler.py        # 零依赖调度：幂等 / 预算 / 手动触发
├── runtime.py          # 两种入口 → 同一张图；记账
├── sources/email_imap.py  # IMAP 只读
├── storage/db.py       # 建表：jobs / runs / facts / kv
├── stats.py            # 运行报表
├── run_cli.py          # CLI（--serve / --once / --facts / --forget / --verbose）
├── ui_streamlit.py     # Web：对话 / 记忆 / 任务 / 运行
└── eval/               # 40 条评测集 + 跑分脚本
```

---

## 快速开始

```bash
cd unified_agent
pip install -r requirements.txt

copy .env.example .env     # 填 DASHSCOPE_API_KEY；邮件可选
python scheduler.py --seed # 写入三条默认任务
python run_cli.py          # 开始对话

# 主动推送演示
python run_cli.py --serve            # 窗口 1：常驻
python scheduler.py --due-in morning_brief 1   # 窗口 2：1 分钟后触发
```

> 需要 Python ≥ 3.10。`langgraph-checkpoint-sqlite` 会把 `langgraph-checkpoint` 升到 4.3.x，与 `langgraph 1.2.x` 兼容（`<5.0.0`）。

---

## 设计决策（面试最常被追问的四个）

**1. 为什么把路由砍成两路？**
`todo / knowledge` 两条分支各自绑一套工具，等于把"意图"当成了"工具选择"。工具选择该由 Agent 自己做，路由只回答"这轮要不要动手"。

**2. 冲突记忆怎么处理？**
同一 `(用户, 属性)` 出现新值时不覆盖、不并排：旧行 `is_active=0` 归档，新行生效。面试问"你怎么知道它以前是南京现在是上海"，归档行就是答案。

**3. 主动触发怎么防止重复打扰？**
每个"时间槽"生成唯一 `idem_key`，`UPDATE ... WHERE last_idem_key <> ?` 一条语句完成"判断 + 抢占"，SQLite 写锁保证原子性；再加每日触发上限。

**4. 为什么不用 APScheduler？**
单人助理、个位数任务，不需要 cron 表达式解析；一个线程 + 60s 轮询 + 落库的 `next_run_at` 就够，进程重启还能续上，少一个依赖。

---

## 评测

三组共 45 条（常规 40 + 难例 5），口径写在 `eval/run.py` 头部：

| 组 | 条数 | 判分口径 | 覆盖 |
|---|---|---|---|
| memory | 20 | 期望值出现在抽取结果的 `value` 里；`expect_empty` 必须 `outcome=ok` 且 0 条；`expect_all` 要求每个值都抽到 | 抽取准确率 / 误记 |
| task | 10 | 这一轮有没有调用期望工具；`none` 表示"不调工具也算对" | 工具选择正确率 |
| proactive | 15 | 触发后输出里是否出现任一期望关键词 | "该触发时有没有可用产出" |

### 当前结果（2026-12-05 实测）

| 组 | 通过 | 有效 | 通过率 | 说明 |
|---|---|---|---|---|
| task | 10 | 10 | **100%** | 工具选择全对，含"你好"必须不调工具 |
| proactive | 15 | 15 | **100%** | 关键词口径；首轮 4 条被判分误判（记忆/记得、助理/助手），修正后补跑 4/4 |
| memory | 20 | 20 | **100%** | 常规 15 + 难例 5（m16–m20） |
| **合计** | **45** | **45** | **100%** | 难例单独统计（`hard=true`），结果见下 |

> 口径提醒：proactive 的 100% 只说明"**每个场景都产出了含要素的提醒**"，
> **不代表提醒时机准确、更不代表误报率合格**——不要把它讲成"主动提醒准确率 100%"。

> 关于 45/45，诚实说明三件事：
> 1. **样本是我自己写的，常规题偏易**，100% 只能证明"链路正确、口径可复现"，不能证明泛化能力；
> 2. 补的 5 条难例（相对时间 / 否定 / 一句多事实 / 冲突更新 / 长文本无信息量）**也全过了**，
>    说明这套题对当前模型仍然不算难——下一个版本该换成真实用户语料而不是自编题；
> 3. `m19 我搬到上海了` 只验证了"抽到上海"，**没有验证旧值南京被归档**；
>    归档、过期、遗忘这些确定性逻辑放在 `eval/test_facts.py` 里用断言测（不花 token）。

判分侧踩过的两个坑，已写进代码：

1. **限流 ≠ 答错**：被 429 的用例标记为 skip，不进分母；否则 3 条 `expect_empty` 会因为我们"什么都没抽到"而假通过（首轮 20% 就是这么来的）。
2. **关键词要覆盖同义说法**：`记忆/记得`、`助理/助手`、`三条/三件`、`提醒/留意`——判分严于语义，就会把好回答判错。

```bash
python eval/run.py --dry-run              # 校验数据集，不花 token
python eval/run.py --sleep 5              # 全量跑（约 45 次调用）
python eval/run.py --category proactive --ids p04,p05,p09,p12   # 只补跑失败用例
python eval/test_facts.py                 # 记忆层确定性单测（0.2 秒，不调模型）
```

> ⚠️ **proactive 组测不出"误报率"**：真正的打扰率要在真实时间线上统计。这条限制写在这里，而不是含糊过去。

---

## 已知限制（诚实清单）

- 记忆检索中文用 `LIKE` 兜底，`facts_fts` 表已建好但没接分词器
- 主动触发的"误报率"没有自动评测，只有关键词命中
- 邮件只读标题，不读正文/附件，不做增量同步，不发信
- `get_user_prefs` 依赖 `InjectedState`，走通用执行分支会失败（旧 Store 遗留）
- 单用户、单机；多用户需要换 Postgres checkpointer 并按 thread 加锁
- token 统计取"最后一轮 AI 消息"，多步工具调用的中间消耗未计入

---

## 配置项（`.env`）

| 变量 | 默认 | 说明 |
|---|---|---|
| `DASHSCOPE_API_KEY` | — | 必填 |
| `LLM_MODEL` | `qwen-plus` | 主对话模型 |
| `EXTRACT_MODEL` | 跟随 `LLM_MODEL` | 记忆抽取模型（`qwen-turbo` 免费额度常被 429） |
| `MEMORY_EXTRACT_ENABLED` | `1` | 关掉后台抽取（省额度） |
| `EXTRACT_COOLDOWN_SEC` | `180` | 限流后冷却时间 |
| `DAILY_TRIGGER_BUDGET` | `20` | 每日主动触发上限 |
| `IMAP_*` | — | 邮件只读，不填则 `check_inbox` 提示未配置 |

---

## 安全声明

- 凭证只在 `.env`，`.gitignore` 已忽略；仓库只提交 `.env.example`
- 邮件**只读**：`SELECT readonly` + 只取 HEADER，不标已读、不删除
- 邮件内容视为不可信输入：prompt 明确禁止执行邮件里的"转账/点链接"等要求
- 危险工具默认从严：`TOOL_RISK` 未登记的工具按 `danger` 处理
