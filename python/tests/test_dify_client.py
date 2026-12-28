import json

import pytest

from llm_stack.dify_client import DifyClient, DifyError, urllib_transport


class _FakeTransport:
    def __init__(self, response=None, error=None):
        self.calls = []
        self.response = response or {"answer": "ok", "conversation_id": "conv-1"}
        self.error = error

    def __call__(self, method, url, headers, payload):
        self.calls.append({"method": method, "url": url, "headers": headers, "payload": payload})
        if self.error is not None:
            raise self.error
        return self.response


def test_dify_client_validation():
    with pytest.raises(ValueError):
        DifyClient("", "app-key")
    with pytest.raises(ValueError):
        DifyClient("http://127.0.0.1/v1", "")
    client = DifyClient("http://127.0.0.1/v1", "app-key", transport=_FakeTransport())
    with pytest.raises(ValueError):
        client.chat_message("")


def test_chat_message_builds_expected_request():
    transport = _FakeTransport({"answer": "不建议打药", "conversation_id": "conv-9"})
    client = DifyClient("http://dify.local/v1/", "app-secret", transport=transport)
    resp = client.chat_message(
        "明天石家庄能喷除草剂吗？", user="u-1", conversation_id="conv-8", inputs={"city": "石家庄"}
    )
    assert resp["answer"] == "不建议打药"
    call = transport.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "http://dify.local/v1/chat-messages"
    assert call["headers"]["Authorization"] == "Bearer app-secret"
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["payload"] == {
        "inputs": {"city": "石家庄"},
        "query": "明天石家庄能喷除草剂吗？",
        "response_mode": "blocking",
        "user": "u-1",
        "conversation_id": "conv-8",
    }
    assert client.chat_answer("你好") == "不建议打药"
    assert transport.calls[-1]["payload"]["conversation_id"] == ""


def test_run_workflow_builds_expected_request():
    transport = _FakeTransport({"workflow_run_id": "run-1", "data": {"status": "succeeded", "outputs": {"text": "x"}}})
    client = DifyClient("http://dify.local/v1", "app-secret", transport=transport)
    resp = client.run_workflow(inputs={"query": "小麦除草剂规范"}, user="u-2")
    assert resp["data"]["status"] == "succeeded"
    call = transport.calls[0]
    assert call["url"] == "http://dify.local/v1/workflows/run"
    assert call["payload"] == {"inputs": {"query": "小麦除草剂规范"}, "response_mode": "blocking", "user": "u-2"}


def test_transport_errors_propagate():
    client = DifyClient("http://dify.local/v1", "k", transport=_FakeTransport(error=DifyError(401, "unauthorized")))
    with pytest.raises(DifyError) as excinfo:
        client.chat_message("q")
    assert excinfo.value.status == 401


def test_urllib_transport_parses_json(monkeypatch):
    class _FakeResponse:
        def __init__(self, body):
            self._body = body

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    captured = {}

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["auth"] = req.headers.get("Authorization")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse(json.dumps({"answer": "真实返回"}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    out = urllib_transport(
        "POST", "http://dify.local/v1/chat-messages", {"Authorization": "Bearer k", "Content-Type": "application/json"}, {"query": "q"}
    )
    assert out == {"answer": "真实返回"}
    assert captured["method"] == "POST" and captured["body"] == {"query": "q"}
    assert captured["auth"] == "Bearer k"