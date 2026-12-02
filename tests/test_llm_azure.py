"""The Azure OpenAI adapter, against a stand-in client (no network, no account)."""

import json
from types import SimpleNamespace

import pytest

from audit_copilot.agents.schemas import RouteDecision
from audit_copilot.llm.azure import AzureOpenAILLM
from audit_copilot.llm.base import ChatRequest, LLMOutputError, Message, ToolCall, ToolSpec


class StubClient:
    def __init__(self, message):
        self.calls = []
        self._message = message
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=self._message)],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30),
        )


def _msg(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _request(**kw):
    base = dict(
        agent="supervisor",
        system="sys",
        messages=[
            Message("user", "hi"),
            Message("assistant", "", tool_calls=[ToolCall("c1", "get_vendor",
                                                          {"vendor_id": "V001"})]),
            Message("tool", '{"vendor_id": "V001"}', tool_call_id="c1", name="get_vendor"),
        ],
        tools=[ToolSpec("get_vendor", "d", {"type": "object", "properties": {}})],
        response_model=RouteDecision,
    )
    base.update(kw)
    return ChatRequest(**base)


def test_request_mapping():
    client = StubClient(_msg('{"next": "policy", "reason": "r"}'))
    llm = AzureOpenAILLM(deployment="gpt-4o-mini", client=client)
    llm.chat(_request())
    sent = client.calls[0]
    assert sent["model"] == "gpt-4o-mini"
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "tool"]
    assert sent["messages"][2]["tool_calls"][0]["function"]["arguments"] == json.dumps(
        {"vendor_id": "V001"}
    )
    assert sent["messages"][3]["tool_call_id"] == "c1"
    assert sent["tools"][0]["function"]["name"] == "get_vendor"
    assert sent["response_format"]["json_schema"]["name"] == "RouteDecision"


def test_structured_answer_is_parsed():
    client = StubClient(_msg('{"next": "policy", "reason": "need clauses"}'))
    resp = AzureOpenAILLM(deployment="d", client=client).chat(_request())
    assert resp.parsed == RouteDecision(next="policy", reason="need clauses")
    assert resp.usage.prompt_tokens == 120


def test_tool_calls_are_returned():
    tc = SimpleNamespace(id="c9", function=SimpleNamespace(name="get_clause",
                                                           arguments='{"clause_id": "PAY-3.1"}'))
    resp = AzureOpenAILLM(deployment="d", client=StubClient(_msg(None, [tc]))).chat(_request())
    assert resp.parsed is None
    assert resp.tool_calls[0].arguments == {"clause_id": "PAY-3.1"}


def test_schema_violation_raises():
    client = StubClient(_msg('{"next": "lunch", "reason": "r"}'))
    with pytest.raises(LLMOutputError):
        AzureOpenAILLM(deployment="d", client=client).chat(_request())


def test_missing_configuration_is_explained(monkeypatch):
    for v in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(RuntimeError, match="AZURE_OPENAI_ENDPOINT"):
        AzureOpenAILLM()
