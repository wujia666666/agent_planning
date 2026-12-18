
# -*- coding: utf-8 -*-
"""
实验二核心：基于 LangGraph Plan-and-Solve 范式 + MCP SSE 协议的智能开户 Agent（可独立运行）。

图结构（StateGraph）：
  START -> planner -> executor --(loop steps)--> executor
                               --(done/aborted)--> synthesizer -> END

所有业务工具（search_knowledge / get_account / create_account / send_email）
均通过 MCPSSEClient 以 SSE 协议远程调用 mcp_sse_server.py 执行。

独立运行示例：
  uv run python plan_solve_agent.py --request "我是孙八，邮箱 test@163.com，申请开通一个审计助教账号用于课程审计。"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import operator
import re
import sys
import uuid
from datetime import datetime
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LOGIN_URL, LOGS_DIR, MCP_SSE_URL
from mcp_sse_client import MCPSSEClient

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

AGENT_ROLE = "企业账户开通与通知智能体（Plan-and-Solve + MCP SSE）"
AGENT_GOAL = (
    "接收开户申请后，先全局拆解规划，再通过 MCP SSE 协议依次检索知识库规则、核查账户唯一性、"
    "创建 SQLite 账户并发送凭据通知邮件，最后汇总脱敏执行报告。"
)


class SiliconFlowChatOpenAI(ChatOpenAI):
    """兼容 SiliconFlow Qwen3-VL / 思考模型将内容或 <tool_call> 放入 reasoning_content 的适配器。"""

    def _create_chat_result(self, response: Any, generation_info: Any = None, **kwargs: Any) -> Any:
        res = super()._create_chat_result(response, generation_info=generation_info, **kwargs)
        for idx, gen in enumerate(res.generations):
            msg = gen.message
            raw_choice = response.choices[idx] if len(response.choices) > idx else None
            reasoning = getattr(raw_choice.message, "reasoning_content", "") if raw_choice else ""

            if not getattr(msg, "tool_calls", None) and reasoning and "<tool_call>" in reasoning:
                parsed = []
                for match in re.findall(r"<tool_call>(.*?)</tool_call>", reasoning, re.DOTALL):
                    try:
                        data = json.loads(match.strip())
                        parsed.append(
                            {
                                "name": data["name"],
                                "args": data.get("arguments", {}),
                                "id": f"call_{uuid.uuid4().hex[:12]}",
                                "type": "tool_call",
                            }
                        )
                    except Exception:
                        pass
                if parsed:
                    msg.tool_calls = parsed

            if not msg.content and reasoning:
                cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", reasoning, flags=re.DOTALL).strip()
                if cleaned:
                    msg.content = cleaned
        return res


class Plan(BaseModel):
    """Planner 输出的结构化有序执行计划。"""

    steps: List[str] = Field(
        description="按依赖顺序排列的开户执行步骤列表，必须包含规则检索、账户查重、账户创建和邮件发送。",
        min_length=3,
    )


class PlanSolveState(TypedDict):
    request: str
    sse_url: str
    offline: bool
    mcp_tools: List[Dict[str, Any]]
    plan: List[str]
    step_index: int
    past_steps: Annotated[List[Dict[str, Any]], operator.add]
    account_result: Optional[Dict[str, Any]]
    email_result: Optional[Dict[str, Any]]
    aborted: bool
    final_output: str


def redact_payload(payload: Any) -> Any:
    """对日志、提示词及轨迹文件中的明文密码进行脱敏。"""
    if not isinstance(payload, dict):
        return payload
    safe = json.loads(json.dumps(payload, ensure_ascii=False))
    if safe.get("password"):
        safe["password"] = "***REDACTED***"
    return safe


def parse_request_fallback(request_text: str) -> Dict[str, str]:
    """在离线模式或参数兜底时解析姓名、邮箱、期望用户名与角色意图。"""
    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", request_text)
    email = email_match.group(0) if email_match else ""

    name_match = re.search(r"(?:姓名|申请人|我是|为)\s*[:：]?\s*([\u4e00-\u9fa5A-Za-z]{2,20})", request_text)
    real_name = name_match.group(1) if name_match else (email.split("@", 1)[0] if email else "")

    username_match = re.search(r"(?:用户名|账号)\s*[:：]?\s*([A-Za-z0-9_]{3,24})", request_text)
    preferred_username = username_match.group(1) if username_match else ""

    role = "USER"
    if any(k in request_text for k in ("管理员", "ADMIN", "admin")):
        role = "ADMIN" if any(k in request_text for k in ("授权", "运维", "审批编号")) else "USER"
    elif any(k in request_text for k in ("审计", "助教", "AUDITOR", "auditor")):
        role = "AUDITOR"

    return {
        "real_name": real_name,
        "email": email,
        "preferred_username": preferred_username,
        "role": role,
    }


def build_llm(temperature: float = 0.1) -> SiliconFlowChatOpenAI:
    return SiliconFlowChatOpenAI(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=temperature,
        timeout=60,
    )


def _convert_mcp_to_openai_tools(mcp_tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
            },
        }
        for t in mcp_tools
    ]


async def planner_node(state: PlanSolveState) -> Dict[str, Any]:
    """【阶段一：Planner】连接 MCP SSE 发现可用工具，并将开户任务分解为全局执行计划。"""
    print(f"\n[Planner] 连接 MCP SSE 服务端发现工具: {state['sse_url']}", flush=True)
    mcp_client = MCPSSEClient(sse_url=state["sse_url"])
    tools = await mcp_client.list_tools_async()
    print(f"[Planner] 已发现 MCP 工具: {[t['name'] for t in tools]}", flush=True)

    default_steps = [
        "步骤1: 调用 search_knowledge 从 FAISS 知识库检索角色权限规则与邮件模板",
        "步骤2: 调用 get_account 检查申请人邮箱是否已注册",
        "步骤3: 调用 create_account 在 SQLite 中创建账户并生成强随机密码",
        "步骤4: 调用 send_email 按角色模板发送账号信息邮件至申请人邮箱",
    ]

    steps = default_steps
    if LLM_API_KEY and not state["offline"]:
        tool_desc = "\n".join(f"- {t['name']}: {t['description']}" for t in tools)
        system_prompt = (
            f"你是 {AGENT_ROLE} 中的全局任务规划器（Planner）。\n"
            f"目标：{AGENT_GOAL}\n"
            f"可用 MCP 工具：\n{tool_desc}\n\n"
            "请将用户开户申请拆解为 4 个按依赖顺序执行的清晰步骤，必须包含："
            "① search_knowledge 检索规范；② get_account 检查邮箱是否已存在；"
            "③ create_account 创建账户；④ send_email 推送凭据邮件。"
        )
        llm = build_llm(temperature=0.1)
        try:
            plan_obj: Plan = await llm.with_structured_output(Plan).ainvoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=state["request"])]
            )
            if plan_obj and plan_obj.steps:
                steps = plan_obj.steps
        except Exception:
            # 兼容不支持 response_format json_schema 的模型，尝试纯文本解析 JSON
            try:
                raw_resp = await llm.ainvoke(
                    [
                        SystemMessage(content=system_prompt + '\n请仅返回 JSON: {"steps": ["...", "..."]}'),
                        HumanMessage(content=state["request"]),
                    ]
                )
                match = re.search(r"\{.*\}", str(raw_resp.content), re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    if isinstance(parsed.get("steps"), list) and len(parsed["steps"]) >= 3:
                        steps = [str(s) for s in parsed["steps"]]
            except Exception:
                pass

    print("[Planner] 生成执行计划:", flush=True)
    for idx, s in enumerate(steps, 1):
        print(f"  {idx}. {s}", flush=True)

    return {"mcp_tools": tools, "plan": steps, "step_index": 0, "aborted": False}


def _select_tool_deterministic(
    step_desc: str,
    state: PlanSolveState,
) -> tuple[str, Dict[str, Any]]:
    """离线模式或 LLM 工具解析兜底时的确定性步骤映射。"""
    parsed = parse_request_fallback(state["request"])
    lower = step_desc.lower()

    # 1. 优先精确匹配步骤中明确指定的 MCP 工具名
    if "send_email" in lower:
        choice = "send_email"
    elif "create_account" in lower:
        choice = "create_account"
    elif "get_account" in lower:
        choice = "get_account"
    elif "search_knowledge" in lower:
        choice = "search_knowledge"
    # 2. 按语义关键词兜底匹配
    elif "邮件" in step_desc or "发送" in step_desc or "通知" in step_desc:
        choice = "send_email"
    elif "创建" in step_desc or "开户" in step_desc:
        choice = "create_account"
    elif "查" in step_desc or "存在" in step_desc or "重复" in step_desc:
        choice = "get_account"
    else:
        choice = "search_knowledge"

    if choice == "search_knowledge":
        return "search_knowledge", {"query": f"{parsed['role']} 角色权限边界 账户创建规则 邮件模板", "top_k": 3}

    if choice == "get_account":
        return "get_account", {"identifier": parsed["email"] or parsed["preferred_username"]}

    if choice == "create_account":
        return "create_account", {
            "real_name": parsed["real_name"],
            "email": parsed["email"],
            "role": parsed["role"],
            "preferred_username": parsed["preferred_username"] or None,
        }

    acc = state.get("account_result") or {}
    role = acc.get("role", "USER")
    if role in ("AUDITOR", "ADMIN"):
        subject = f"【安全通知】您的 {role} 权限账户已开通"
        content = (
            "您申请的高级权限账户已完成创建并生效。"
            "请妥善保管初始凭据，切勿将账号密码转发他人，所有敏感操作将被记录在审计日志中。"
        )
    else:
        subject = "【业务系统】您的账户已开通，请查收登录凭据"
        content = (
            "您的业务系统个人账户已通过审核并创建成功。"
            "请使用下方的初始账号与密码登录系统，并在首次登录后及时修改密码以保障账户安全。"
        )
    return "send_email", {
        "to_email": acc.get("email", parsed["email"]),
        "subject": subject,
        "content": content,
        "recipient_name": acc.get("real_name", parsed["real_name"]),
        "username": acc.get("username"),
        "password": acc.get("password"),
        "role": role,
        "login_url": LOGIN_URL,
    }


async def executor_node(state: PlanSolveState) -> Dict[str, Any]:
    """【阶段二：Executor】按计划逐步通过 MCP SSE 客户端调用工具。"""
    idx = state["step_index"]
    step_desc = state["plan"][idx]
    print(f"\n[Executor] 执行 Step {idx + 1}/{len(state['plan'])}: {step_desc}", flush=True)

    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = {}

    if LLM_API_KEY and not state["offline"]:
        llm = build_llm(temperature=0.1).bind_tools(_convert_mcp_to_openai_tools(state["mcp_tools"]))
        history_summary = json.dumps(state.get("past_steps", []), ensure_ascii=False)
        acc_safe = json.dumps(redact_payload(state.get("account_result")), ensure_ascii=False)
        prompt = (
            f"原始申请：{state['request']}\n"
            f"当前需要执行的计划步骤：{step_desc}\n"
            f"已完成步骤记录：{history_summary}\n"
            f"已创建账户摘要（若有）：{acc_safe}\n"
            f"默认系统登录地址：{LOGIN_URL}\n\n"
            "请为当前步骤选择并调用最合适的一个 MCP 工具。"
            "注意：\n"
            "1. 如果涉及管理员 ADMIN 申请但未提供授权说明，create_account 时请降级授予 USER；\n"
            "2. 调用 send_email 时，login_url 请传默认系统登录地址，username/role 请严格与已创建账户一致。"
        )
        try:
            ai_msg = await llm.ainvoke(
                [SystemMessage(content="你是 Plan-and-Solve 执行器，每次只为当前步骤发起 1 个精准的 MCP 工具调用。"), HumanMessage(content=prompt)]
            )
            calls = getattr(ai_msg, "tool_calls", None) or []
            if calls:
                tool_name = calls[0]["name"]
                raw_args = calls[0].get("args", {})
                tool_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except Exception:
            tool_name = None

    if not tool_name:
        tool_name, tool_args = _select_tool_deterministic(step_desc, state)

    # 安全校验与真实凭据自动注入（防止 LLM 在发信时填入脱敏占位符 ***REDACTED***）
    acc = state.get("account_result")
    if tool_name == "send_email":
        if not acc or not acc.get("success"):
            obs = {"success": False, "error": "前置账户未创建成功，熔断跳过 send_email"}
            return {
                "step_index": idx + 1,
                "aborted": True,
                "past_steps": [{"step": idx + 1, "plan": step_desc, "tool": tool_name, "args": {}, "observation": obs}],
            }
        tool_args["to_email"] = acc["email"]
        tool_args["username"] = acc["username"]
        tool_args["password"] = acc["password"]
        tool_args["role"] = acc["role"]
        tool_args.setdefault("recipient_name", acc["real_name"])
        tool_args["login_url"] = LOGIN_URL

    mcp_client = MCPSSEClient(sse_url=state["sse_url"])
    obs = await mcp_client.call_tool_async(tool_name, tool_args)

    safe_args = redact_payload(tool_args)
    safe_obs = redact_payload(obs)
    print(f"  -> MCP Tool: {tool_name}({json.dumps(safe_args, ensure_ascii=False)})", flush=True)
    print(f"  <- MCP Resp: {json.dumps(safe_obs, ensure_ascii=False)}", flush=True)

    updates: Dict[str, Any] = {
        "step_index": idx + 1,
        "past_steps": [{"step": idx + 1, "plan": step_desc, "tool": tool_name, "args": safe_args, "observation": safe_obs}],
    }

    if tool_name == "create_account":
        updates["account_result"] = obs
        if not obs.get("success"):
            updates["aborted"] = True
    elif tool_name == "send_email":
        updates["email_result"] = obs

    return updates


def should_continue(state: PlanSolveState) -> Literal["executor", "synthesizer"]:
    """条件路由：若遇熔断或计划执行完毕则进入 Synthesizer，否则继续执行下一步。"""
    if state.get("aborted") or state["step_index"] >= len(state["plan"]):
        return "synthesizer"
    return "executor"


async def synthesizer_node(state: PlanSolveState) -> Dict[str, Any]:
    """【阶段三：Synthesizer】汇总计划、MCP 工具执行结果，生成最终脱敏汇报。"""
    print("\n[Synthesizer] 正在汇总全部执行结果...", flush=True)
    acc_safe = redact_payload(state.get("account_result"))
    email_res = state.get("email_result")

    if LLM_API_KEY and not state["offline"]:
        llm = build_llm(temperature=0.2)
        summary_prompt = (
            f"原始申请：{state['request']}\n"
            f"执行计划：{json.dumps(state['plan'], ensure_ascii=False)}\n"
            f"各步 MCP 调用结果：{json.dumps(state['past_steps'], ensure_ascii=False)}\n\n"
            "请输出简洁清晰的中文总结报告：说明分配的用户名、角色与邮件通知结果，严禁输出明文密码。"
        )
        try:
            resp = await llm.ainvoke(
                [SystemMessage(content="你是智能开户结果汇总助手，必须准确客观且不泄露密码明文。"), HumanMessage(content=summary_prompt)]
            )
            if resp.content:
                return {"final_output": str(resp.content).strip()}
        except Exception:
            pass

    if acc_safe and acc_safe.get("success"):
        mail_msg = (email_res or {}).get("message") or (email_res or {}).get("error") or "未发送"
        return {
            "final_output": (
                f"已完成 Plan-and-Solve 开户流程：账号 `{acc_safe['username']}`（角色 `{acc_safe['role']}`），"
                f"邮件通知状态：{mail_msg}。"
            )
        }

    err = (acc_safe or {}).get("error") or "前置校验未通过"
    return {"final_output": f"开户流程已中止：{err}。"}


def build_plan_solve_graph():
    workflow = StateGraph(PlanSolveState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "executor")
    workflow.add_conditional_edges("executor", should_continue, {"executor": "executor", "synthesizer": "synthesizer"})
    workflow.add_edge("synthesizer", END)
    return workflow.compile()


def save_trace(result_state: Dict[str, Any]) -> str:
    trace = {
        "architecture": "LangGraph Plan-and-Solve + MCP SSE",
        "role": AGENT_ROLE,
        "goal": AGENT_GOAL,
        "request": result_state["request"],
        "sse_url": result_state["sse_url"],
        "plan": result_state.get("plan", []),
        "steps": result_state.get("past_steps", []),
        "account": redact_payload(result_state.get("account_result")),
        "email": result_state.get("email_result"),
        "final_output": result_state.get("final_output", ""),
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_file = LOGS_DIR / f"agent_trace_{stamp}.json"
    out_file.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(out_file)


async def run_once(request_text: str, sse_url: str, offline: bool) -> Dict[str, Any]:
    app = build_plan_solve_graph()
    init_state: PlanSolveState = {
        "request": request_text,
        "sse_url": sse_url,
        "offline": offline,
        "mcp_tools": [],
        "plan": [],
        "step_index": 0,
        "past_steps": [],
        "account_result": None,
        "email_result": None,
        "aborted": False,
        "final_output": "",
    }
    final_state = await app.ainvoke(init_state)
    trace_file = save_trace(final_state)
    print("\n" + "=" * 70, flush=True)
    print("最终总结:", final_state.get("final_output", ""), flush=True)
    print("轨迹存档:", trace_file, flush=True)
    return {"state": final_state, "trace_file": trace_file}


async def interactive_loop(sse_url: str, offline: bool) -> None:
    print(f"已启动交互模式（MCP SSE: {sse_url}），输入 'q' 退出。")
    while True:
        req = input("\n请输入开户申请: ").strip()
        if not req:
            continue
        if req.lower() in ("q", "quit", "exit"):
            break
        await run_once(req, sse_url=sse_url, offline=offline)


def main() -> None:
    parser = argparse.ArgumentParser(description="实验二：LangGraph Plan-and-Solve + MCP SSE Agent")
    parser.add_argument("--request", default="", help="开户申请内容（留空进入交互模式）")
    parser.add_argument("--sse-url", default=MCP_SSE_URL, help="MCP SSE 服务端地址")
    parser.add_argument("--offline", action="store_true", help="离线规划模式（不请求大模型，仍真实调用 MCP SSE）")
    args = parser.parse_args()

    print(f"Agent 角色: {AGENT_ROLE}")
    print(f"MCP SSE   : {args.sse_url}")
    if args.request:
        asyncio.run(run_once(args.request, sse_url=args.sse_url, offline=args.offline))
    else:
        asyncio.run(interactive_loop(sse_url=args.sse_url, offline=args.offline))


if __name__ == "__main__":
    main()
