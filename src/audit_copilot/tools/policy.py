"""The policy agent's tools: hybrid search over clauses and exact clause lookup."""

from __future__ import annotations

from typing import Any

from audit_copilot.llm.base import ToolSpec
from audit_copilot.rag.index import PolicyIndex
from audit_copilot.tools.base import Tool


def policy_tools(index: PolicyIndex) -> list[Tool]:
    def search_policies(query: str, k: int = 4) -> list[dict[str, Any]]:
        k = max(1, min(int(k), 8))
        return [
            {
                "clause_id": h.chunk.clause_id,
                "policy": h.chunk.policy_title,
                "section": h.chunk.section,
                "text": h.chunk.text,
                "score": round(h.score, 4),
            }
            for h in index.search(query, k)
        ]

    def get_clause(clause_id: str) -> dict[str, Any]:
        c = index.get(clause_id.strip())
        if c is None:
            return {"clause_id": clause_id, "found": False}
        return {
            "clause_id": c.clause_id,
            "found": True,
            "policy": c.policy_title,
            "section": c.section,
            "text": c.text,
        }

    return [
        Tool(
            ToolSpec(
                "search_policies",
                "Hybrid keyword and semantic search over the internal policies. Returns the "
                "best-matching clauses with their IDs and full text.",
                {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "minimum": 1, "maximum": 8},
                    },
                    "required": ["query"],
                },
            ),
            search_policies,
        ),
        Tool(
            ToolSpec(
                "get_clause",
                "Exact text of one policy clause by ID, e.g. PAY-3.1.",
                {
                    "type": "object",
                    "properties": {"clause_id": {"type": "string"}},
                    "required": ["clause_id"],
                },
            ),
            get_clause,
        ),
    ]
