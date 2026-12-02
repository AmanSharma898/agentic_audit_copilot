"""Wraps any model so every request and answer lands in the decision log."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from audit_copilot.llm.base import LLM, ChatRequest, ChatResponse


class RecordingLLM:
    def __init__(self, inner: LLM, sink: Callable[[str | None, dict[str, Any]], None]) -> None:
        self.inner = inner
        self.name = inner.name
        self.sink = sink  # sink(case_id, event)

    def chat(self, request: ChatRequest) -> ChatResponse:
        case_id = (request.context.get("case") or {}).get("case_id")
        event: dict[str, Any] = {
            "agent": request.agent,
            "model": self.inner.name,
            "system": request.system,
            "messages": [
                {"role": m.role, "content": m.content, "name": m.name,
                 "tool_calls": [{"name": t.name, "arguments": t.arguments} for t in m.tool_calls]}
                for m in request.messages
            ],
            "tools": [t.name for t in request.tools],
            "schema": request.response_model.__name__ if request.response_model else None,
        }
        try:
            resp = self.inner.chat(request)
        except Exception as e:
            self.sink(case_id, {**event, "error": f"{type(e).__name__}: {e}"})
            raise
        self.sink(case_id, {
            **event,
            "response": {
                "content": resp.content,
                "parsed": resp.parsed.model_dump() if resp.parsed else None,
                "tool_calls": [{"name": t.name, "arguments": t.arguments}
                               for t in resp.tool_calls],
            },
            "usage": {"prompt_tokens": resp.usage.prompt_tokens,
                      "completion_tokens": resp.usage.completion_tokens},
        })
        return resp
