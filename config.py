"""
=============================================================================
统一 Agent 全局配置文件
=============================================================================
合并自 todo_agent / rag_agent / rag_doc_qa 三个项目的配置。
=============================================================================
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ==================== LLM 大模型配置 ====================
LLM_MODEL = os.getenv("LLM_MODEL", "qwen4-max")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
LLM_API_KEY = os.getenv("DASHSCOPE_API_KEY")
LLM_TEMPERATURE = 0.0          # Agent 场景温度设为 0

# ==================== Embedding 嵌入模型配置 ====================
EMBEDDING_MODEL = "text-embedding-v4"

# ==================== 检索配置 ====================
TOP_K = 4                      # 每次检索返回文档块数量

# ==================== Chroma 向量库配置 ====================
# 默认读取随项目一起提供的 chroma_db/（开箱即用）；
# 也可通过环境变量 CHROMA_PERSIST_DIR 指向其他已构建的向量索引目录。
CHROMA_PERSIST_DIR = os.getenv(
    "CHROMA_PERSIST_DIR",
    os.path.join(os.path.dirname(__file__), "chroma_db"),
)
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "rag_agent_knowledge")

# ==================== TODO 数据存储配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TODOS_FILE = os.path.join(DATA_DIR, "todos.json")

# ==================== 本地状态库（SQLite） ====================
# 会话 CheckPoint、定时任务、长期记忆、运行日志统一落这一个库，重启不丢。
DB_PATH = os.getenv("ASSISTANT_DB", os.path.join(DATA_DIR, "assistant.db"))

# ==================== 用户与会话 ====================
# 单人助理：CLI、Web、定时触发共用同一个 thread_id，
# "我说过的话"和"它自己触发的提醒"才落在同一条会话线上。
DEFAULT_USER_ID = os.getenv("ASSISTANT_USER_ID", "user_default")

# ==================== 调度器（主动性） ====================
SCHEDULER_ENABLED = os.getenv("SCHEDULER_ENABLED", "1") != "0"
SCHEDULER_INTERVAL_SEC = int(os.getenv("SCHEDULER_INTERVAL_SEC", "60"))
# 每日主动触发上限，防止定时任务把 API 额度烧光（0 = 不限制）
DAILY_TRIGGER_BUDGET = int(os.getenv("DAILY_TRIGGER_BUDGET", "20"))

# ==================== 长期记忆 ====================
# 抽取用便宜模型：这件事只需要"读一段话、判断哪几条值得记"，不需要推理能力。
# 默认跟随主模型——免费额度下 qwen-turbo 经常被限流（429），
# 默认值跟着 LLM_MODEL 才不会一上来就撞墙；有额度时再显式指回便宜模型。
EXTRACT_MODEL = os.getenv("EXTRACT_MODEL") or LLM_MODEL
# 每次注入 prompt 的记忆条数上限
MEMORY_TOP_K = int(os.getenv("MEMORY_TOP_K", "6"))
MEMORY_EXTRACT_ENABLED = os.getenv("MEMORY_EXTRACT_ENABLED", "1") != "0"
# 低于这个重要度的抽取结果直接丢弃，防止"今天心情不错"也被写进记忆
FACT_MIN_IMPORTANCE = float(os.getenv("FACT_MIN_IMPORTANCE", "0.3"))
# 抽取撞 429 时的重试次数与退避基数（免费额度下很常见，不要吓到用户）
EXTRACT_MAX_RETRIES = int(os.getenv("EXTRACT_MAX_RETRIES", "2"))
EXTRACT_RETRY_BASE_SEC = float(os.getenv("EXTRACT_RETRY_BASE_SEC", "3"))
# 两次抽取之间的最小间隔，避免连着几轮把 QPM 打满
EXTRACT_MIN_INTERVAL_SEC = float(os.getenv("EXTRACT_MIN_INTERVAL_SEC", "10"))
# 连续限流后进入冷却的时间：免费额度下它基本每轮都会 429，不如停一会儿再来
EXTRACT_COOLDOWN_SEC = float(os.getenv("EXTRACT_COOLDOWN_SEC", "180"))

# ==================== 邮件（IMAP 只读） ====================
# 注意：QQ/163 邮箱这里填的是"授权码"，不是登录密码。
# 只读 INBOX、只取 HEADER，不下载正文、不发送、不删除。
IMAP_HOST = os.getenv("IMAP_HOST", "")
IMAP_PORT = int(os.getenv("IMAP_PORT", "993"))
IMAP_USER = os.getenv("IMAP_USER", "")
IMAP_PASSWORD = os.getenv("IMAP_PASSWORD", "")
IMAP_FOLDER = os.getenv("IMAP_FOLDER", "INBOX")
EMAIL_LOOKBACK_DAYS = int(os.getenv("EMAIL_LOOKBACK_DAYS", "1"))

# ==================== 用户长期记忆存储配置 ====================
STORE_NAMESPACE = ("user_prefs",)   # InMemoryStore 命名空间
