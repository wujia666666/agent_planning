## 项目结构

- `.env` / `.env.example`：本项目独立配置（`MCP_SSE_HOST`、`MCP_SSE_PORT`、`MCP_SSE_URL`、`LLM_*`、`SMTP_*`、`EMBEDDING_MODEL_PATH`、`FAISS_PYTHON`）
- `pyproject.toml` / `requirements.txt`：基于 `uv` 管理的独立运行环境（`langgraph`、`langchain-openai`、`mcp`、`uvicorn`、`starlette`、`pydantic`）
- `knowledge/`：账户规则、角色权限与邮件模板知识库文本
- `config.py`：仅读取本项目 `.env` 的配置加载模块
- `rag_store.py`：FAISS 向量知识库索引构建与检索（支持进程内 FAISS 与持久化 `FAISS_PYTHON` Worker 双模式）
- `db_manager.py`：SQLite 账户创建、唯一性校验与加盐 SHA-256 密码存储（`data/exp2_users.db`）
- `email_service.py`：SMTP SSL / STARTTLS 真实发信与本地 `logs/outbox/` 沙箱回退服务
- **`mcp_sse_server.py`**：**独立运行的 MCP SSE 服务端**，暴露 `search_knowledge`、`get_account`、`create_account`、`send_email`
- **`mcp_sse_client.py`**：**独立运行的 MCP SSE 客户端**，连接 SSE 服务端完成工具发现与远程调用（同时供 Agent 导入复用）
- **`plan_solve_agent.py`**：**独立运行的 LangGraph Plan-and-Solve Agent**（`planner -> executor (循环) -> synthesizer`）

## 环境准备

如尚未初始化虚拟环境，在当前目录执行：

```powershell
cd C:\Users\gxd_2\Desktop\rag\experiments\exp2_agent_planning
uv sync
```

## 独立启动命令

### 1. 启动 MCP SSE 服务端（终端 1，默认监听 `http://127.0.0.1:8002/sse`）

```powershell
cd C:\Users\gxd_2\Desktop\rag\experiments\exp2_agent_planning
.venv\Scripts\python.exe -u mcp_sse_server.py --host 127.0.0.1 --port 8002
```

### 2. 单独运行 MCP SSE 客户端测试（终端 2，可选）

```powershell
cd C:\Users\gxd_2\Desktop\rag\experiments\exp2_agent_planning

# 列出服务端暴露的所有 MCP 工具并执行冒烟测试
.venv\Scripts\python.exe -u mcp_sse_client.py --sse-url http://127.0.0.1:8002/sse --smoke-test

# 单独调用指定 MCP 工具
.venv\Scripts\python.exe -u mcp_sse_client.py --sse-url http://127.0.0.1:8002/sse --call search_knowledge --args "{\"query\":\"AUDITOR 权限\"}"
```

### 3. 单独运行 LangGraph Plan-and-Solve Agent（终端 2 / 终端 3）

```powershell
cd C:\Users\gxd_2\Desktop\rag\experiments\exp2_agent_planning

# 单次运行模式（使用 .env 中的 LLM_API_KEY 进行 Plan-and-Solve 规划，并通过 MCP SSE 调用工具）
.venv\Scripts\python.exe -u plan_solve_agent.py --sse-url http://127.0.0.1:8002/sse --request "我是陈十，邮箱 your_email@163.com，申请开通一个审计助教账号用于课程审计。"

# 离线规划模式（不请求大模型 API，仍真实通过 MCP SSE 调用服务端工具）
.venv\Scripts\python.exe -u plan_solve_agent.py --offline --sse-url http://127.0.0.1:8002/sse --request "我是王五，邮箱 wangwu@example.com，申请开通一个审计助教账号用于课程审计。"

# 交互式对话模式（不传 --request）
.venv\Scripts\python.exe -u plan_solve_agent.py --sse-url http://127.0.0.1:8002/sse
```
