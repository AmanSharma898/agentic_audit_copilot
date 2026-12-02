"""Split policy documents into one chunk per numbered clause.

Clause-level chunks keep the clause ID attached to its text, so every retrieval result is
citable as-is. Tables and lists under a clause stay with that clause; an annex becomes one
chunk with the ID ``<POLICY>-ANNEX-<letter>``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

CLAUSE_RE = re.compile(r"^(?P<id>[A-Z]+-\d+\.\d+)\s+(?P<text>.+)$")
SECTION_RE = re.compile(r"^##\s+(?P<title>.+?)\s*$")
TITLE_RE = re.compile(r"^#\s+(?P<title>.+?)\s*$")
POLICY_ID_RE = re.compile(r"Policy ID:\s*(?P<id>[A-Z]+)")
ANNEX_RE = re.compile(r"^Annex\s+(?P<letter>[A-Z])\b")


@dataclass(frozen=True)
class Chunk:
    clause_id: str
    policy_id: str
    policy_title: str
    section: str
    text: str

    @property
    def search_text(self) -> str:
        return f"{self.clause_id} {self.policy_title} {self.section} {self.text}"


def chunk_policy(path: str | Path) -> list[Chunk]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    title, policy_id, section = "", "", ""
    chunks: list[Chunk] = []
    current: dict | None = None

    def close() -> None:
        nonlocal current
        if current and current["lines"]:
            chunks.append(
                Chunk(
                    clause_id=current["id"],
                    policy_id=policy_id,
                    policy_title=title,
                    section=current["section"],
                    text="\n".join(current["lines"]).strip(),
                )
            )
        current = None

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if m := TITLE_RE.match(line):
            title = m["title"]
            continue
        if not policy_id and (m := POLICY_ID_RE.search(line)):
            policy_id = m["id"]
            continue
        if m := SECTION_RE.match(line):
            close()
            section = m["title"]
            if a := ANNEX_RE.match(section):
                current = {"id": f"{policy_id}-ANNEX-{a['letter']}", "section": section,
                           "lines": [section]}
            continue
        if m := CLAUSE_RE.match(line):
            close()
            current = {"id": m["id"], "section": section, "lines": [m["text"]]}
            continue
        if current is not None and not line.startswith("|---"):
            current["lines"].append(line)
    close()
    return chunks


def chunk_folder(folder: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.md")):
        chunks.extend(chunk_policy(path))
    return chunks
