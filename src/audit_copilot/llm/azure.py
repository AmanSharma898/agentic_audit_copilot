"""Azure OpenAI adapter (chat completions with tool calling and structured output)."""

from __future__ import annotations

import json
import os
from typing import Any

from pydantic import ValidationError

from audit_copilot.llm.base import (
    ChatRequest,
    ChatResponse,
    LLMOutputError,
    Message,
    ToolCall,
    Usage,
)

DEFAULT_API_VERSION = "2024-10-21"


class AzureOpenAILLM:
    """Chat model deployed in Azure OpenAI.

    Configuration comes from arguments or these environment variables:
    ``AZURE_OPENAI_ENDPOINT``, ``AZURE_OPENAI_API_KEY``, ``AZURE_OPENAI_DEPLOYMENT``
    (the deployment name, e.g. ``gpt-4o-mini``) and optionally ``AZURE_OPENAI_API_VERSION``.
    """

    name = "azure-openai"

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        deployment: str | None = None,
        api_version: str | None = None,
        temperature: float = 0.0,
        client: Any | None = None,
    ) -> None:
        self.deployment = deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "")
        self.temperature = temperature
        if client is not None:
            self.client = client
        else:
            missing = [
                v
                for v, val in (
                    ("AZURE_OPENAI_ENDPOINT", endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT")),
                    ("AZURE_OPENAI_API_KEY", api_key or os.environ.get("AZURE_OPENAI_API_KEY")),
                    ("AZURE_OPENAI_DEPLOYMENT", self.deployment),
                )
                if not val
            ]
            if missing:
                raise RuntimeError(
                    "Azure OpenAI is not configured; set " + ", ".join(missing)
                    + " (or run with --llm fake)."
                )
            from openai import AzureOpenAI

            self.client = AzureOpenAI(
                azure_endpoint=endpoint or os.environ["AZURE_OPENAI_ENDPOINT"],
                api_key=api_key or os.environ["AZURE_OPENAI_API_KEY"],
                api_version=api_version
                or os.environ.get("AZURE_OPENAI_API_VERSION", DEFAULT_API_VERSION),
            )

    @staticmethod
    def _message(m: Message) -> dict[str, Any]:
        if m.role == "tool":
            return {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
        if m.role == "assistant" and m.tool_calls:
            return {
                "role": "assistant",
                "content": m.content or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in m.tool_calls
                ],
            }
        return {"role": m.role, "content": m.content}

    def build_kwargs(self, request: ChatRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.deployment,
            "messages": [{"role": "system", "content": request.system}]
            + [self._message(m) for m in request.messages],
            "temperature": self.temperature,
        }
        if request.tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in request.tools
            ]
        if request.response_model is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.response_model.__name__,
                    "schema": request.response_model.model_json_schema(),
                },
            }
        return kwargs

    def chat(self, request: ChatRequest) -> ChatResponse:
        resp = self.client.chat.completions.create(**self.build_kwargs(request))
        msg = resp.choices[0].message
        tool_calls = [
            ToolCall(tc.id, tc.function.name, json.loads(tc.function.arguments or "{}"))
            for tc in (msg.tool_calls or [])
        ]
        usage = (
            Usage(resp.usage.prompt_tokens, resp.usage.completion_tokens)
            if getattr(resp, "usage", None)
            else Usage()
        )
        parsed = None
        content = msg.content or ""
        if not tool_calls and request.response_model is not None:
            try:
                parsed = request.response_model.model_validate_json(content)
            except ValidationError as e:
                raise LLMOutputError(content, str(e)) from e
        return ChatResponse(content=content, tool_calls=tool_calls, parsed=parsed, usage=usage)
