"""Load the evaluation sheet, parse the gold section citations out of the expected answers, score retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import openpyxl

SEC_LIST_RE = re.compile(
    r"(?i)(?:sub-)?sections?\s*((?:\d+(?:\.\d+)*)(?:\s*(?:,|and|&|/)\s*\d+(?:\.\d+)*)*)")
PAREN_RE = re.compile(r"\(\s*(\d+\.\d+(?:\.\d+)*[a-z]?(?:\s*,\s*\d+\.\d+(?:\.\d+)*[a-z]?)*)\s*\)")
NUM_RE = re.compile(r"\d+(?:\.\d+)*")

# The sheet cites the Code of Conduct as "Section 9"; in the manual it has no number, so the chunker calls it 9.4.
GOLD_ALIASES = {"Code of Conduct": "9.4"}


def extract_sections(text: str) -> list[str]:
    """Every section number mentioned in `text` ('Sections 5.2.4 and 5.2.7', '(3.6.3)', '(9.3.5a)', 'sub-section 9.2.4')."""
    found: list[str] = []
    for m in SEC_LIST_RE.finditer(text):
        found.extend(NUM_RE.findall(m.group(1)))
    for m in PAREN_RE.finditer(text):
        found.extend(NUM_RE.findall(m.group(1)))
    for phrase, sec in GOLD_ALIASES.items():
        if phrase in text:
            found = [f for f in found if f != "9"] + [sec]
    return list(dict.fromkeys(found))


@dataclass
class Item:
    n: int
    question: str
    expected: str
    gold: list[str] = field(default_factory=list)          # section ids named in the expected answer
    abstain: bool = False                                   # the manual does not contain the answer


def load_items(path: str | Path) -> list[Item]:
    wb = openpyxl.load_workbook(path)
    ws = wb.active
    items = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[1] is None:
            continue
        exp = str(row[2] or "")
        items.append(Item(int(row[0]), str(row[1]).strip(), exp.strip(), extract_sections(exp),
                          abstain=exp.strip().lower().startswith(("not specified", "neither is specified"))))
    return items


def section_matches(chunk_sections, gold: str) -> bool:
    """A chunk satisfies a gold section when it carries that section or one nested inside it."""
    return any(s == gold or s.startswith(gold + ".") for s in chunk_sections)


def retrieval_metrics(item: Item, retrieved_chunks, known_ids: set[str]) -> dict:
    """Gold ids that do not exist in the manual (the sheet cites e.g. 9.2.4) are ignored for scoring."""
    gold = [g for g in item.gold if any(k == g or k.startswith(g + ".") for k in known_ids)]
    if not gold:
        return {"scored": False, "any_hit": None, "all_hit": None, "rr": None}
    covered = [any(section_matches(c.sections, g) for c in retrieved_chunks) for g in gold]
    rr = 0.0
    for rank, c in enumerate(retrieved_chunks, 1):
        if any(section_matches(c.sections, g) for g in gold):
            rr = 1.0 / rank
            break
    return {"scored": True, "any_hit": any(covered), "all_hit": all(covered), "rr": rr}
