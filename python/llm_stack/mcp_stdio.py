"""Minimal MCP (Model Context Protocol) stdio server/client in pure Python stdlib.

对应 docs/11-dify-langchain-mcp.md：
    - 传输：stdio，newline-delimited JSON-RPC 2.0（每行一条消息）
    - 方法：initialize / notifications/initialized / ping / tools/list / tools/call
    - McpServer:        把本仓库 ToolRegistry 暴露为 MCP 工具（name / description / inputSchema）
    - serve_stdio:      从 stdin 读消息、向 stdout 写响应，直到 EOF
    - McpStdioClient:   启动 MCP server 子进程，initialize -> tools/list -> tools/call，
                        并可用 register_into(registry) 把远端工具接入 AgentLoop

说明：这里只实现 MCP 的 tools 子集，便于离线理解协议；生产可直接用官方 `mcp` SDK。
"""

from __future__ import annotations

import json
import subprocess
from typing import Any, TextIO

from .rag_agent import ToolCall, ToolRegistry

PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "llm-stack-rag-mcp", "version": "0.1.0"}


def _result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class McpServer:
    """MCP tools server（无 I/O，纯消息处理，便于单测）。"""

    def __init__(self, tools: ToolRegistry, server_info: dict[str, Any] | None = None) -> None:
        self.tools = tools
        self.server_info = dict(server_info or SERVER_INFO)

    def handle(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or "method" not in message:
            req_id = message.get("id") if isinstance(message, dict) else None
            return _error(req_id, -32600, "Invalid Request")
        method = str(message["method"])
        is_notification = "id" not in message
        req_id = message.get("id")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return None if is_notification else _error(req_id, -32602, "params must be an object")

        if method == "notifications/initialized" or (is_notification and method.startswith("notifications/")):
            return None
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": self.server_info,
            }
            return None if is_notification else _result(req_id, result)
        if method == "ping":
            return None if is_notification else _result(req_id, {})
        if method == "tools/list":
            tools = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "inputSchema": t["function"].get("parameters", {"type": "object", "properties": {}}),
                }
                for t in self.tools.openai_tools()
            ]
            return None if is_notification else _result(req_id, {"tools": tools})
        if method == "tools/call":
            name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            if name not in self.tools:
                return None if is_notification else _error(req_id, -32602, f"Unknown tool: {name}")
            if not isinstance(arguments, dict):
                return None if is_notification else _error(req_id, -32602, "arguments must be an object")
            try:
                text = self.tools.execute(ToolCall(id="mcp", name=name, arguments=arguments))
                payload = {"content": [{"type": "text", "text": text}], "isError": False}
            except Exception as exc:  # 工具异常按 MCP 约定作为 isError 结果返回
                payload = {"content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True}
            return None if is_notification else _result(req_id, payload)
        return None if is_notification else _error(req_id, -32601, f"Method not found: {method}")


def serve_stdio(server: McpServer, stdin: TextIO, stdout: TextIO) -> int:
    """newline-delimited JSON-RPC 循环，返回处理的消息条数（EOF 结束）。"""
    handled = 0
    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            response: dict[str, Any] | None = _error(None, -32700, "Parse error")
        else:
            if isinstance(message, list):
                response = _error(None, -32600, "Batch requests are not supported")
            else:
                response = server.handle(message)
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()
        handled += 1
    return handled


class McpStdioError(RuntimeError):
    """MCP 通信或协议错误。"""


class McpStdioClient:
    """最小 MCP stdio 客户端：启动 `command` 子进程并按 JSON-RPC 交互。"""

    def __init__(self, command: list[str], cwd: str | None = None, timeout: float = 30.0) -> None:
        if not command:
            raise ValueError("command must not be empty")
        self.command = list(command)
        self.timeout = timeout
        self._proc = subprocess.Popen(
            self.command,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._next_id = 0
        self.server_info: dict[str, Any] = {}
        self.protocol_version = ""

    def _send(self, payload: dict[str, Any]) -> None:
        if self._proc.stdin is None:
            raise McpStdioError("stdin is closed")
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _read_message(self) -> dict[str, Any]:
        if self._proc.stdout is None:
            raise McpStdioError("stdout is closed")
        line = self._proc.stdout.readline()
        if not line:
            stderr = ""
            if self._proc.stderr is not None:
                try:
                    stderr = self._proc.stderr.read()
                except Exception:
                    stderr = ""
            raise McpStdioError(f"MCP server closed stdout; stderr={stderr[:500]}")
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise McpStdioError(f"invalid JSON from server: {line[:200]}") from exc
        if not isinstance(message, dict):
            raise McpStdioError("server returned a non-object message")
        return message

    def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._next_id += 1
        req_id = self._next_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self._send(payload)
        while True:
            message = self._read_message()
            if message.get("id") != req_id:
                continue  # 跳过服务端通知 / 其他响应
            if "error" in message:
                err = message["error"]
                raise McpStdioError(f"{method} failed: {err.get('code')} {err.get('message')}")
            return message.get("result")

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send(payload)

    def initialize(self) -> dict[str, Any]:
        result = self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "llm-stack-client", "version": "0.1.0"},
            },
        )
        result = result or {}
        self.server_info = dict(result.get("serverInfo", {}))
        self.protocol_version = str(result.get("protocolVersion", ""))
        self.notify("notifications/initialized")
        return result

    def list_tools(self) -> list[dict[str, Any]]:
        result = self.request("tools/list", {}) or {}
        return list(result.get("tools", []))

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> tuple[str, bool]:
        result = self.request("tools/call", {"name": name, "arguments": arguments or {}}) or {}
        texts = [str(block.get("text", "")) for block in result.get("content", []) if block.get("type") == "text"]
        return "\n".join(texts), bool(result.get("isError", False))

    def register_into(self, registry: ToolRegistry) -> list[str]:
        """把 MCP server 暴露的工具注册进本地 ToolRegistry，可直接交给 AgentLoop 使用。"""
        registered: list[str] = []
        for tool in self.list_tools():
            name = str(tool["name"])
            description = str(tool.get("description", ""))
            schema = tool.get("inputSchema") or {"type": "object", "properties": {}}

            def _call(_name: str = name, **kwargs: Any) -> str:
                text, is_error = self.call_tool(_name, kwargs)
                if is_error:
                    raise RuntimeError(text)
                return text

            registry.register(name, description, schema, _call)
            registered.append(name)
        return registered

    def close(self) -> None:
        proc = self._proc
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    def __enter__(self) -> "McpStdioClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()