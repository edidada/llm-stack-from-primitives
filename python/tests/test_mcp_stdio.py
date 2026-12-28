import io
import json
import subprocess
import sys
from pathlib import Path

from llm_stack.mcp_stdio import McpServer, McpStdioClient, PROTOCOL_VERSION, serve_stdio
from llm_stack.rag_agent import AgentLoop, ModelReply, ToolCall, ToolRegistry

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mcp_rag_server.py"

WEATHER_PARAMS = {
    "type": "object",
    "properties": {"city": {"type": "string", "description": "城市名"}},
    "required": ["city"],
}

RAG_PARAMS = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "检索关键词"}},
    "required": ["query"],
}


def _registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        "get_weather",
        "查询指定城市明天的实时天气预报",
        WEATHER_PARAMS,
        lambda city: f"{city}明天：中雨，风力6级，温度18℃",
    )
    reg.register(
        "search_agri_rag",
        "检索农业知识库",
        RAG_PARAMS,
        lambda query: f"[1] 针对 {query}：风力大于3级时严禁喷施除草剂",
    )
    return reg


def _req(req_id, method, params=None):
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def test_mcp_server_initialize_and_tools_list():
    server = McpServer(_registry())
    init = server.handle(
        _req(
            1,
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
        )
    )
    assert init["result"]["protocolVersion"] == PROTOCOL_VERSION
    assert init["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert init["result"]["serverInfo"]["name"] == "llm-stack-rag-mcp"
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    listed = server.handle(_req(2, "tools/list"))
    tools = listed["result"]["tools"]
    assert [t["name"] for t in tools] == ["get_weather", "search_agri_rag"]
    assert tools[0]["inputSchema"]["required"] == ["city"]
    assert tools[1]["description"] == "检索农业知识库"


def test_mcp_server_tools_call_success_and_error():
    server = McpServer(_registry())
    ok = server.handle(
        _req(3, "tools/call", {"name": "get_weather", "arguments": {"city": "石家庄"}})
    )
    assert ok["result"]["isError"] is False
    assert "中雨" in ok["result"]["content"][0]["text"]
    missing = server.handle(_req(4, "tools/call", {"name": "get_weather", "arguments": {}}))
    assert missing["result"]["isError"] is True
    assert "TOOL_ERROR" not in missing["result"]["content"][0]["text"]
    assert "missing required arguments" in missing["result"]["content"][0]["text"]
    unknown = server.handle(_req(5, "tools/call", {"name": "nope", "arguments": {}}))
    assert unknown["error"]["code"] == -32602


def test_mcp_server_unknown_method_ping_and_invalid_request():
    server = McpServer(_registry())
    assert server.handle(_req(6, "ping"))["result"] == {}
    err = server.handle(_req(7, "resources/list"))
    assert err["error"]["code"] == -32601
    bad = server.handle({"id": 8, "method": "ping"})
    assert bad["error"]["code"] == -32600
    # 通知（无 id）不产生响应
    assert server.handle({"jsonrpc": "2.0", "method": "ping"}) is None


def test_serve_stdio_handles_parse_error_and_notifications():
    server = McpServer(_registry())
    payload = "\n".join(
        [
            "not-json",
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps(_req(1, "ping")),
        ]
    )
    stdout = io.StringIO()
    handled = serve_stdio(server, io.StringIO(payload + "\n"), stdout)
    assert handled == 3
    lines = [json.loads(x) for x in stdout.getvalue().splitlines()]
    assert len(lines) == 2
    assert lines[0]["error"]["code"] == -32700
    assert lines[1] == {"jsonrpc": "2.0", "id": 1, "result": {}}


def test_mcp_stdio_server_subprocess_roundtrip():
    payload = "\n".join(
        [
            json.dumps(
                _req(
                    1,
                    "initialize",
                    {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "pytest", "version": "0"}},
                ),
                ensure_ascii=False,
            ),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps(_req(2, "tools/list")),
            json.dumps(
                _req(3, "tools/call", {"name": "search_agri_rag", "arguments": {"query": "石家庄明天能喷除草剂吗"}}),
                ensure_ascii=False,
            ),
        ]
    ) + "\n"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(responses) == 3
    assert responses[0]["result"]["serverInfo"]["name"] == "llm-stack-rag-mcp"
    names = [t["name"] for t in responses[1]["result"]["tools"]]
    assert names == ["get_weather", "search_agri_rag"]
    text = responses[2]["result"]["content"][0]["text"]
    assert responses[2]["result"]["isError"] is False
    assert "严禁喷施除草剂" in text


class _ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, tools=None):
        return self.replies.pop(0)


def test_mcp_stdio_client_discovers_tools_and_drives_agent_loop():
    client = McpStdioClient([sys.executable, str(SCRIPT)], timeout=30.0)
    try:
        init = client.initialize()
        assert init["protocolVersion"] == PROTOCOL_VERSION
        assert client.server_info.get("name") == "llm-stack-rag-mcp"
        tools = client.list_tools()
        assert {t["name"] for t in tools} == {"get_weather", "search_agri_rag"}
        text, is_error = client.call_tool("get_weather", {"city": "石家庄"})
        assert is_error is False and "中雨" in text

        reg = ToolRegistry()
        names = client.register_into(reg)
        assert set(names) == {"get_weather", "search_agri_rag"}

        model = _ScriptedModel(
            [
                ModelReply(tool_calls=[ToolCall(id="c1", name="search_agri_rag", arguments={"query": "喷除草剂 风力"})]),
                ModelReply(content="依据 MCP 工具结果：风力大于3级不要打药。"),
            ]
        )
        result = AgentLoop(model, reg, max_steps=4).run("明天能喷除草剂吗？")
        assert result.stop_reason == "final"
        obs = result.trace[0].results[0]
        assert obs["name"] == "search_agri_rag" and obs["ok"] is True
        assert "严禁喷施除草剂" in obs["content"]
    finally:
        client.close()


def test_mcp_stdio_client_rejects_empty_command():
    try:
        McpStdioClient([])
        raise AssertionError("should have raised")
    except ValueError:
        pass