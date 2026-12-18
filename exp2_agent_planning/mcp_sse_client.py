# -*- coding: utf-8 -*-
"""
实验二 MCP SSE 客户端（可独立运行，也可被 Plan-and-Solve Agent 导入调用）：
通过 SSE 协议连接 mcp_sse_server.py，完成工具发现与远程工具调用。

独立运行示例：
  uv run python mcp_sse_client.py --list
  uv run python mcp_sse_client.py --smoke-test
  uv run python mcp_sse_client.py --call search_knowledge --args "{\"query\":\"AUDITOR 权限\"}"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List
from urllib.parse import urlparse

from mcp import ClientSession
from mcp.client.sse import sse_client

try:
    import httpx2 as _mcp_httpx
except ImportError:
    import httpx as _mcp_httpx

from config import MCP_SSE_URL

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


class MCPSSEClient:
    """MCP SSE 协议客户端封装。"""

    def __init__(
        self,
        sse_url: str = MCP_SSE_URL,
        timeout: float = 10.0,
        sse_read_timeout: float = 120.0,
    ):
        self.sse_url = sse_url
        self.timeout = timeout
        self.sse_read_timeout = sse_read_timeout

    @asynccontextmanager
    async def session(self) -> AsyncIterator[ClientSession]:
        """建立并初始化 MCP SSE 会话上下文（本机地址自动禁用系统代理避免 502）。"""
        host = (urlparse(self.sse_url).hostname or "").lower()
        is_local = host in ("127.0.0.1", "localhost", "::1")

        def _client_factory(headers: Any = None, timeout: Any = None, auth: Any = None) -> Any:
            kwargs: Dict[str, Any] = {"follow_redirects": False}
            if timeout is not None:
                kwargs["timeout"] = timeout
            if headers is not None:
                kwargs["headers"] = headers
            if auth is not None:
                kwargs["auth"] = auth
            if is_local:
                kwargs["trust_env"] = False
            return _mcp_httpx.AsyncClient(**kwargs)

        async with sse_client(
            url=self.sse_url,
            timeout=self.timeout,
            sse_read_timeout=self.sse_read_timeout,
            httpx_client_factory=_client_factory,
        ) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as mcp_session:
                await mcp_session.initialize()
                yield mcp_session

    @staticmethod
    def _parse_tool_result(result: Any) -> Dict[str, Any]:
        texts = [c.text for c in (result.content or []) if getattr(c, "type", "") == "text" and hasattr(c, "text")]
        raw_text = "\n".join(texts).strip()
        if not raw_text:
            return {"success": True, "raw": ""}
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                return parsed
            return {"success": True, "data": parsed}
        except Exception:
            return {"success": True, "raw": raw_text}

    async def list_tools_async(self) -> List[Dict[str, Any]]:
        async with self.session() as mcp_session:
            resp = await mcp_session.list_tools()
            tools: List[Dict[str, Any]] = []
            for tool in resp.tools:
                schema = getattr(tool, "input_schema", getattr(tool, "inputSchema", {}))
                tools.append(
                    {
                        "name": tool.name,
                        "description": tool.description or "",
                        "inputSchema": schema if isinstance(schema, dict) else {},
                    }
                )
            return tools

    async def call_tool_async(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        async with self.session() as mcp_session:
            res = await mcp_session.call_tool(tool_name, arguments=arguments)
            return self._parse_tool_result(res)

    async def call_tool_in_session(
        self, mcp_session: ClientSession, tool_name: str, arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        res = await mcp_session.call_tool(tool_name, arguments=arguments)
        return self._parse_tool_result(res)

    def list_tools(self) -> List[Dict[str, Any]]:
        return asyncio.run(self.list_tools_async())

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        return asyncio.run(self.call_tool_async(tool_name, arguments))


async def run_cli_async(args: argparse.Namespace) -> None:
    client = MCPSSEClient(sse_url=args.sse_url)

    print(f"[MCP Client] 正在连接 SSE 服务端: {args.sse_url}")
    async with client.session() as mcp_session:
        if args.list or args.smoke_test:
            resp = await mcp_session.list_tools()
            print(f"[MCP Client] 已发现 {len(resp.tools)} 个工具:")
            for idx, t in enumerate(resp.tools, 1):
                schema = getattr(t, "input_schema", getattr(t, "inputSchema", {}))
                props = list((schema if isinstance(schema, dict) else {}).get("properties", {}).keys())
                print(f"  {idx}. {t.name}({', '.join(props)}) - {t.description}")

        if args.smoke_test:
            print("\n[MCP Client] 冒烟测试 1: 调用 search_knowledge ...")
            kb_res = await client.call_tool_in_session(
                mcp_session, "search_knowledge", {"query": "AUDITOR 权限说明与邮件模板", "top_k": 2}
            )
            print("返回:", json.dumps(kb_res, ensure_ascii=False, indent=2))

            print("\n[MCP Client] 冒烟测试 2: 调用 get_account ...")
            acc_res = await client.call_tool_in_session(
                mcp_session, "get_account", {"identifier": "nonexistent@example.com"}
            )
            print("返回:", json.dumps(acc_res, ensure_ascii=False, indent=2))

        if args.call:
            tool_args = json.loads(args.args)
            print(f"\n[MCP Client] 调用工具 {args.call} 参数={tool_args}")
            res = await client.call_tool_in_session(mcp_session, args.call, tool_args)
            print("返回:", json.dumps(res, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="实验二 MCP SSE 客户端")
    parser.add_argument("--sse-url", default=MCP_SSE_URL, help="MCP SSE 服务端地址")
    parser.add_argument("--list", action="store_true", help="列出服务端工具列表")
    parser.add_argument("--smoke-test", action="store_true", help="执行工具发现与只读工具冒烟测试")
    parser.add_argument("--call", default="", help="指定要调用的工具名")
    parser.add_argument("--args", default="{}", help="调用工具的 JSON 参数")
    args = parser.parse_args()

    if not args.list and not args.smoke_test and not args.call:
        args.smoke_test = True

    asyncio.run(run_cli_async(args))


if __name__ == "__main__":
    main()
