# -*- coding: utf-8 -*-
"""实验二全局配置（Plan-and-Solve LangGraph + MCP SSE）。"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
LOGS_DIR = BASE_DIR / "logs"
OUTBOX_DIR = LOGS_DIR / "outbox"

for _d in (DATA_DIR, KNOWLEDGE_DIR, LOGS_DIR, OUTBOX_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file(BASE_DIR / ".env")


def resolve_embedding_model() -> str:
    custom = os.getenv("EMBEDDING_MODEL_PATH", "").strip()
    if custom:
        return custom
    local_in_project = BASE_DIR / "model" / "bge-small-zh-v1.5"
    if local_in_project.exists():
        return str(local_in_project)
    return "BAAI/bge-small-zh-v1.5"


SQLITE_DB_PATH = Path(os.getenv("SQLITE_DB_PATH", str(DATA_DIR / "exp2_users.db")))
FAISS_INDEX_PATH = DATA_DIR / "faiss.index"
CHUNKS_META_PATH = DATA_DIR / "chunks.json"
EMAIL_LOG_CSV = LOGS_DIR / "email_send_log.csv"
EMBEDDING_MODEL_PATH = resolve_embedding_model()

# MCP SSE 服务配置
MCP_SSE_HOST = os.getenv("MCP_SSE_HOST", "127.0.0.1").strip()
MCP_SSE_PORT = int(os.getenv("MCP_SSE_PORT", "8002"))
MCP_SSE_URL = os.getenv("MCP_SSE_URL", f"http://{MCP_SSE_HOST}:{MCP_SSE_PORT}/sse").strip()

# LLM 配置（兼容 OpenAI / SiliconFlow / DeepSeek）
LLM_API_KEY = (
    os.getenv("LLM_API_KEY")
    or os.getenv("SILICONFLOW_API_KEY")
    or os.getenv("OPENAI_API_KEY")
    or ""
).strip()
LLM_BASE_URL = (
    os.getenv("LLM_BASE_URL")
    or os.getenv("SILICONFLOW_BASE_URL")
    or "https://api.siliconflow.cn/v1"
).strip().rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL") or os.getenv("MODEL_NAME") or "Qwen/Qwen3-VL-8B-Instruct"

# SMTP 邮件配置
SMTP_HOST = (os.getenv("SMTP_HOST") or os.getenv("DEFAULT_SMTP_HOST") or "smtp.qq.com").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT") or os.getenv("DEFAULT_SMTP_PORT") or "465")
SMTP_USER = (os.getenv("SMTP_USER") or os.getenv("DEFAULT_SENDER") or "").strip()
SMTP_PASSWORD = (os.getenv("SMTP_PASSWORD") or os.getenv("DEFAULT_AUTH_CODE") or "").strip()
SMTP_USE_SSL = (os.getenv("SMTP_USE_SSL") or os.getenv("DEFAULT_USE_SSL") or str(SMTP_PORT == 465)).strip().lower() == "true"
SMTP_FROM_NAME = (os.getenv("SMTP_FROM_NAME") or os.getenv("DEFAULT_FROM_NAME") or "实验二智能开户Agent").strip()
EMAIL_MODE = os.getenv("EMAIL_MODE", "auto").strip().lower()
LOGIN_URL = os.getenv("LOGIN_URL", "http://localhost:8080/index.html").strip()
