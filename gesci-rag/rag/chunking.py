"""Chunking for the GESCI HR manual.

Two strategies:

* ``section`` (default) - split the manual on its own numbered headings (``5.2.7 Carry forward of leave``),
  keep each section whole when it is short, and only window long sections on sentence boundaries with overlap.
  Every chunk is prefixed with a breadcrumb (``[Chapter 5: Attendance and Leave | Section 5.2.7 ...]``) so the
  embedding sees the heading and the answer can cite the section.
* ``fixed`` - plain sliding word window over the whole text (the original ``index.py`` approach, 1000/200).
  Each word still remembers which section it came from so retrieval can be scored with the same metrics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .textutil import split_sentences, word_count

PAGE_RE = re.compile(r"^--- Page (\d+) ---\s*$")
PUA_RE = re.compile(r"[- ]")          # Word bullet glyphs / non-breaking spaces from the PDF-to-txt export
CHAPTER_RE = re.compile(r"^(1 1|\d{1,2})\s*\.?\s*([A-Z][A-Z ,&/\-]+)$")
SUB_RE = re.compile(r"^(\d+(?:\.\d+)+)\.?\s*([A-Z].{0,100})$")
PRELUDE_RE = re.compile(r"^(\d)\.\s+([A-Z][^\n]{2,60})$")

CHAPTER_NAMES = {
    "0": "Foreword and Introduction",
    "P": "Preliminary Provisions",
    "2": "Duties, Rights and Obligations",
    "3": "Recruitment and Appointment",
    "4": "Remuneration and Benefits",
    "5": "Attendance and Leave",
    "6": "Travel Policy",
    "7": "Performance Management and Staff Development",
    "8": "Safety, Health and Welfare at Work",
    "9": "Grievance, Disciplinary and Dismissal Policy",
    "10": "Separation from Service",
    "11": "Information and Communication Technology Policies",
}


@dataclass
class Section:
    id: str
    title: str
    chapter: str
    lines: list[tuple[str, int]] = field(default_factory=list)  # (text, page)

    @property
    def text(self) -> str:
        return "\n".join(t for t, _ in self.lines)

    @property
    def pages(self) -> tuple[int, int]:
        ps = [p for _, p in self.lines]
        return (min(ps), max(ps)) if ps else (0, 0)


@dataclass
class Chunk:
    id: int
    text: str                      # what gets embedded / shown to the LLM (breadcrumb + body)
    sections: tuple[str, ...]      # every section id whose text is (partly) in this chunk
    title: str
    chapter: str
    page_start: int
    page_end: int

    @property
    def primary(self) -> str:
        return self.sections[0] if self.sections else ""

    @property
    def words(self) -> int:
        return word_count(self.text)


def parse_sections(raw: str) -> list[Section]:
    """Split the txt (with '--- Page N ---' markers) into numbered sections."""
    sections: list[Section] = []
    cur = Section("0", CHAPTER_NAMES["0"], "0")
    sections.append(cur)
    chapter_no = 1            # last chapter number seen (chapter 1 is the prelude)
    page = 1
    skip_caps_tail = False
    for line in raw.splitlines():
        m = PAGE_RE.match(line)
        if m:
            page = int(m.group(1))
            continue
        s = PUA_RE.sub(" ", line).strip()
        if not s:
            continue

        new = None
        if page < 4:
            pass                                                     # cover / foreword / introduction
        elif page <= 6:                                              # prelude: "1. SCOPE AND PURPOSE" ... "6. Staff Records"
            pm = PRELUDE_RE.match(s)
            if pm and len(s) < 70 and not s.endswith("."):
                new = (f"P{pm.group(1)}", pm.group(2).strip().title(), "P")
        else:
            cm = CHAPTER_RE.match(s)
            if cm:
                n = cm.group(1).replace(" ", "")
                if int(n) == chapter_no + 1 or (chapter_no == 1 and n == "2"):
                    chapter_no = int(n)
                    new = (n, CHAPTER_NAMES.get(n, cm.group(2).title()), n)
                    skip_caps_tail = True
            if new is None:
                sm = SUB_RE.match(s)
                if sm and sm.group(1).split(".")[0] == str(chapter_no):
                    new = (sm.group(1), sm.group(2).strip().rstrip(":"), str(chapter_no))
            if new is None and chapter_no == 9 and s == "Code of Conduct":
                # The Code of Conduct + OFFENCES list has no number of its own in the manual (it sits between 9.3.6 and
                # 9.4.1). The evaluation sheet cites it as "Section 9.4 Offences", so give it that id.
                new = ("9.4", "Code of Conduct and Offences", "9")
        if new:
            cur = Section(new[0], new[1], new[2])
            cur.lines.append((s, page))
            sections.append(cur)
            continue
        if skip_caps_tail and s.isupper() and len(s.split()) <= 4:
            continue                                               # wrapped chapter title ("MANAGEMENT / AND / STAFF ...")
        skip_caps_tail = False
        cur.lines.append((s, page))
    return [s for s in sections if len(s.lines) > 0]


# --------------------------------------------------------------------------------------------
def _split_long_sentence(sent: str, max_words: int) -> list[str]:
    w = sent.split()
    if len(w) <= int(max_words * 1.5):
        return [sent]
    return [" ".join(w[i:i + max_words]) for i in range(0, len(w), max_words)]


def _window(sents: list[str], max_words: int, overlap_words: int) -> list[list[str]]:
    pieces: list[str] = []
    for s in sents:
        pieces.extend(_split_long_sentence(s, max_words))
    out: list[list[str]] = []
    i = 0
    while i < len(pieces):
        cur: list[str] = []
        n = 0
        j = i
        while j < len(pieces) and (not cur or n + word_count(pieces[j]) <= max_words):
            cur.append(pieces[j])
            n += word_count(pieces[j])
            j += 1
        out.append(cur)
        if j >= len(pieces):
            break
        back, k = 0, j
        while k > i + 1 and back < overlap_words:
            k -= 1
            back += word_count(pieces[k])
        i = max(k, i + 1)
    return out


def _breadcrumb(sec_ids: list[str], title: str, chapter: str) -> str:
    label = ", ".join(sec_ids)
    plural = "Sections" if len(sec_ids) > 1 else "Section"
    cname = CHAPTER_NAMES.get(chapter, "")
    prefix = f"Chapter {chapter}: {cname} | " if chapter not in ("0", "P") else f"{cname} | "
    return f"[{prefix}{plural} {label} {title}]"


def chunk_by_section(sections: list[Section], max_words: int, overlap_words: int, min_words: int = 25) -> list[Chunk]:
    # 1) fold tiny sections (heading-only parents like "8.1 Safety Statement") into the next one in the same chapter
    merged: list[tuple[list[str], str, str, str, tuple[int, int]]] = []   # (ids, title, chapter, text, pages)
    pending: list[tuple[str, str, str, tuple[int, int]]] = []
    for pos, sec in enumerate(sections):
        pending.append((sec.id, sec.title, sec.text, sec.pages))
        total = sum(word_count(t) for _, _, t, _ in pending)
        if total < min_words and pos + 1 < len(sections) and sections[pos + 1].chapter == sec.chapter:
            continue                                   # too small to stand alone: carry into the next section
        ids = [p[0] for p in pending]
        title = pending[-1][1]
        text = "\n".join(p[2] for p in pending)
        pages = (min(p[3][0] for p in pending), max(p[3][1] for p in pending))
        merged.append((ids, title, sec.chapter, text, pages))
        pending = []

    # 2) window long sections
    chunks: list[Chunk] = []
    for ids, title, chapter, text, pages in merged:
        sents = split_sentences(text)
        if word_count(text) <= int(max_words * 1.3):
            parts = [sents]
        else:
            parts = _window(sents, max_words, overlap_words)
        for part in parts:
            body = "\n".join(part)
            chunks.append(Chunk(
                id=len(chunks),
                text=f"{_breadcrumb(ids, title, chapter)}\n{body}",
                sections=tuple(ids), title=title, chapter=chapter,
                page_start=pages[0], page_end=pages[1],
            ))
    return chunks


def chunk_fixed(sections: list[Section], max_words: int, overlap_words: int) -> list[Chunk]:
    words: list[tuple[str, str, str, str, int]] = []   # (word, section id, title, chapter, page)
    sec_len: dict[int, int] = {}
    for si, sec in enumerate(sections):
        for text, page in sec.lines:
            words.extend((w, f"{sec.id}\x00{si}", sec.title, sec.chapter, page) for w in text.split())
        sec_len[si] = sum(len(t.split()) for t, _ in sec.lines)
    step = max(1, max_words - overlap_words)
    chunks: list[Chunk] = []
    for start in range(0, len(words), step):
        win = words[start:start + max_words]
        # A window only counts as "containing" a section if it holds a meaningful part of it (>= 30 words, or all of
        # a shorter section) - otherwise a few boundary words would make every big window look like it covers everything.
        cnt: dict[str, int] = {}
        for w in win:
            cnt[w[1]] = cnt.get(w[1], 0) + 1
        keep = [k for k, n in cnt.items() if n >= min(30, sec_len[int(k.split("\x00")[1])])]
        ids = tuple(dict.fromkeys(k.split("\x00")[0] for k in (keep or [win[0][1]])))
        chunks.append(Chunk(
            id=len(chunks), text=" ".join(w[0] for w in win), sections=ids,
            title=win[0][2], chapter=win[0][3], page_start=win[0][4], page_end=win[-1][4],
        ))
        if start + max_words >= len(words):
            break
    return chunks


def build_chunks(raw: str, mode: str = "section", max_words: int = 300, overlap_words: int = 50,
                 min_words: int = 25) -> list[Chunk]:
    sections = parse_sections(raw)
    if mode == "section":
        return chunk_by_section(sections, max_words, overlap_words, min_words)
    if mode == "fixed":
        return chunk_fixed(sections, max_words, overlap_words)
    raise ValueError(f"unknown chunk mode {mode!r}")
