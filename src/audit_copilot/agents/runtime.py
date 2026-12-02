"""A small tool-calling loop shared by the agents.

The model either asks for tools (run, results fed back) or gives its final structured answer.
Schema errors are fed back once per turn; after ``max_turns`` the model must answer without
tools.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from audit_copilot.llm.base import (
    LLM,
    ChatRequest,
    LLMOutputError,
    Message,
    Usage,
)
from audit_copilot.tools.base import ToolBox


class AgentError(RuntimeError):
    pass


@dataclass
class AgentRun:
    output: BaseModel
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    turns: int = 0


def render_input(title: str, data: dict[str, Any]) -> str:
    return f"{title}\n\n```json\n{json.dumps(data, indent=2, default=str)}\n```"


def run_agent(
    llm: LLM,
    *,
    agent: str,
    system: str,
    user: str,
    response_model: type[BaseModel],
    context: dict[str, Any],
    toolbox: ToolBox | None = None,
    max_turns: int = 6,
    max_format_retries: int = 2,
) -> AgentRun:
    messages = [Message("user", user)]
    run = AgentRun(output=None)  # type: ignore[arg-type]
    format_errors = 0
    while True:
        run.turns += 1
        use_tools = toolbox is not None and run.turns <= max_turns
        request = ChatRequest(
            agent=agent,
            system=system,
            messages=messages,
            tools=toolbox.specs if use_tools else [],
            response_model=response_model,
            context=context,
        )
        try:
            resp = llm.chat(request)
        except LLMOutputError as e:
            format_errors += 1
            if format_errors > max_format_retries:
                raise AgentError(f"{agent}: no valid answer after {format_errors} tries") from e
            messages += [
                Message("assistant", e.content),
                Message("user", f"That did not match the schema: {e.error}. Answer again."),
            ]
            continue
        run.usage = run.usage + resp.usage

        if resp.tool_calls and use_tools:
            messages.append(Message("assistant", resp.content, tool_calls=resp.tool_calls))
            for call in resp.tool_calls:
                result = toolbox.run(call)  # type: ignore[union-attr]
                run.tool_calls.append({"tool": call.name, "arguments": call.arguments})
                messages.append(
                    Message("tool", result, tool_call_id=call.id, name=call.name)
                )
            continue
        if resp.parsed is not None:
            run.output = resp.parsed
            return run

        format_errors += 1
        if format_errors > max_format_retries:
            raise AgentError(f"{agent}: no structured answer")
        messages += [
            Message("assistant", resp.content),
            Message("user", "Give your final answer now as JSON matching the schema."),
        ]


def tool_result_json(result: str) -> Any:
    """Parse a tool message back into data (used by the fake model)."""
    try:
        return json.loads(result)
    except json.JSONDecodeError:
        return result
