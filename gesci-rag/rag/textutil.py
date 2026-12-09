"""Small text helpers shared by retrieval, the extractive generator and the heuristic judge."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be been being by can could do does for from had has have how i if in into is it its
    may must no not of on or our shall should so than that the their them then there these they this to under
    upon was were what when where which who whom why will with within would you your any all each other such
    also per""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def stem(tok: str) -> str:
    """Very light suffix stripping, enough to match 'notice'/'notices', 'accrues'/'accrue'."""
    if len(tok) > 5 and tok.endswith("ing"):
        tok = tok[:-3]
    elif len(tok) > 4 and tok.endswith("ed"):
        tok = tok[:-2]
    elif len(tok) > 4 and tok.endswith("es"):
        tok = tok[:-2]
    elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        tok = tok[:-1]
    return tok


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    if not keep_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [stem(t) for t in toks]


def word_count(text: str) -> int:
    return len(text.split())


def approx_tokens(text: str) -> int:
    """Rough LLM token estimate (English averages ~1.33 tokens per word). Used only for cost *estimates*."""
    return int(round(word_count(text) * 1.33))


_SENT_SPLIT = re.compile(r"(?<=[.;:?!])\s+(?=[A-Z•(\d\"“])")


def split_sentences(text: str) -> list[str]:
    """Split on newlines (the source txt keeps one paragraph per line) and sentence punctuation."""
    out: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        out.extend(s.strip() for s in _SENT_SPLIT.split(para) if s.strip())
    return out


NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "twelve": "12", "fifteen": "15", "sixteen": "16",
    "twenty": "20", "thirty": "30",
}
