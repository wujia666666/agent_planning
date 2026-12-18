# -*- coding: utf-8 -*-
"""
实验二 MCP SSE 服务端（可独立运行）：
基于 MCP (Model Context Protocol) 的 SSE 传输模式对外暴露四个核心工具：
1. search_knowledge : FAISS RAG 知识库检索
2. get_account      : SQLite 账户查询
3. create_account   : SQLite 账户创建（强随机密码 + 加盐 SHA-256 哈希）
4. send_email       : SMTP / 本地 Outbox 邮件发送

独立启动命令：
  uv run python mcp_sse_server.py --host 127.0.0.1 --port 8002
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Optional

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

from config import LOGIN_URL, MCP_SSE_HOST, MCP_SSE_PORT
from db_manager import SqliteAccountDB
from email_service import send_notification_email
from rag_store import FaissKnowledgeBase

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

mcp_server = MCPServer(
    name="exp2-account-mcp-sse",
    instructions=(
        "面向账户开通与邮件通知场景的 MCP SSE 工具服务，"
        "提供 FAISS RAG 规则检索、SQLite 账户管理与 SMTP/沙箱邮件发送能力。"
    ),
)

_db = SqliteAccountDB()
_kb = FaissKnowledgeBase()


@mcp_server.tool(
    name="search_knowledge",
    description="基于 FAISS 向量库检索账户命名规则、密码策略、角色权限说明与邮件模板。",
)
async def search_knowledge_tool(query: str, top_k: int = 3) -> str:
    hits = await asyncio.to_thread(_kb.search, query=query, top_k=top_k)
    return json.dumps({"success": True, "hits": hits}, ensure_ascii=False)


@mcp_server.tool(
    name="get_account",
    description="根据用户名或邮箱查询 SQLite 数据库中是否已存在对应账户。",
)
async def get_account_tool(identifier: str) -> str:
    user = await asyncio.to_thread(_db.get_by_email_or_username, identifier)
    if not user:
        return json.dumps({"success": False, "error": f"未找到账户: {identifier}"}, ensure_ascii=False)
    return json.dumps({"success": True, "user": user}, ensure_ascii=False)


@mcp_server.tool(
    name="create_account",
    description="在 SQLite 数据库中创建新账户，自动生成唯一用户名和强随机密码并哈希存储。",
)
async def create_account_tool(
    real_name: str,
    email: str,
    role: str = "USER",
    preferred_username: Optional[str] = None,
) -> str:
    result = await asyncio.to_thread(
        _db.create_account,
        real_name=real_name,
        email=email,
        role=role,
        preferred_username=preferred_username,
        created_by="PLAN_SOLVE_MCP_AGENT",
    )
    return json.dumps(result, ensure_ascii=False)


@mcp_server.tool(
    name="send_email",
    description="向用户发送账户开通通知邮件（包含账号、初始密码、角色与系统登录地址）。",
)
async def send_email_tool(
    to_email: str,
    subject: str,
    content: str,
    recipient_name: str = "用户",
    username: Optional[str] = None,
    password: Optional[str] = None,
    role: Optional[str] = None,
    login_url: Optional[str] = None,
) -> str:
    details = {}
    if username:
        details["登录账号"] = username
    if password:
        details["初始密码"] = password
    if role:
        details["分配角色"] = role

    res = await asyncio.to_thread(
        send_notification_email,
        to_email=to_email,
        subject=subject,
        content=content,
        recipient_name=recipient_name,
        details=details or None,
        login_url=login_url or LOGIN_URL,
    )
    return json.dumps(res, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="实验二 MCP SSE 服务端")
    parser.add_argument("--host", default=MCP_SSE_HOST, help="监听主机地址")
    parser.add_argument("--port", type=int, default=MCP_SSE_PORT, help="监听端口")
    args = parser.parse_args()

    print(f"[MCP SSE Server] 正在预热 FAISS 知识库索引与向量模型...", flush=True)
    _kb.warmup()
    print(f"[MCP SSE Server] 正在启动服务: http://{args.host}:{args.port}/sse", flush=True)

    try:
        mcp_server.run(transport="sse", host=args.host, port=args.port)
    except TypeError:
        if hasattr(mcp_server, "settings"):
            mcp_server.settings.host = args.host
            mcp_server.settings.port = args.port
        mcp_server.run(transport="sse")


if __name__ == "__main__":
    main()
