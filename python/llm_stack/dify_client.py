"""Minimal Dify API client (stdlib only).

对应 docs/11-dify-langchain-mcp.md。Dify 是开源 LLMOps 平台（Docker Compose 私有化部署），
在它上面可以可视化搭知识库（RAG）与工作流/Agent，然后通过 Service API 从代码里调用：

    POST {base_url}/chat-messages      对话型应用（Chatflow / Agent / 聊天助手）
    POST {base_url}/workflows/run      工作流型应用
    Header: Authorization: Bearer {app_api_key}   (Dify 控制台「访问 API」里创建的应用密钥)

本客户端只做请求构造与 JSON 编解码，传输层可注入（单元测试用假 transport，不联网）。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable

Transport = Callable[[str, str, dict[str, str], dict[str, Any] | None], dict[str, Any]]


class DifyError(RuntimeError):
    """Dify API 返回非 2xx 状态码。"""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"Dify API error {status}: {body[:300]}")
        self.status = status
        self.body = body


def urllib_transport(
    method: str, url: str, headers: dict[str, str], payload: dict[str, Any] | None
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - 仅访问用户配置的 Dify 地址
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise DifyError(exc.code, exc.read().decode("utf-8", "replace")) from exc
    return json.loads(raw) if raw else {}


class DifyClient:
    """Dify Service API 最小客户端（阻塞模式）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        transport: Transport | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url must not be empty")
        if not api_key:
            raise ValueError("api_key must not be empty")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._transport: Transport = transport or urllib_transport

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def chat_message(
        self,
        query: str,
        user: str = "llm-stack",
        conversation_id: str = "",
        inputs: dict[str, Any] | None = None,
        response_mode: str = "blocking",
    ) -> dict[str, Any]:
        """对话型应用：POST /chat-messages，blocking 模式直接返回完整 answer。"""
        if not query:
            raise ValueError("query must not be empty")
        payload: dict[str, Any] = {
            "inputs": inputs or {},
            "query": query,
            "response_mode": response_mode,
            "user": user,
            "conversation_id": conversation_id,
        }
        return self._transport("POST", f"{self.base_url}/chat-messages", self._headers(), payload)

    def chat_answer(self, query: str, user: str = "llm-stack") -> str:
        """对话型应用：只取 answer 字段。"""
        return str(self.chat_message(query, user=user).get("answer", ""))

    def run_workflow(
        self,
        inputs: dict[str, Any] | None = None,
        user: str = "llm-stack",
        response_mode: str = "blocking",
    ) -> dict[str, Any]:
        """工作流型应用：POST /workflows/run，返回 {workflow_run_id, data: {status, outputs, ...}}。"""
        payload: dict[str, Any] = {
            "inputs": inputs or {},
            "response_mode": response_mode,
            "user": user,
        }
        return self._transport("POST", f"{self.base_url}/workflows/run", self._headers(), payload)