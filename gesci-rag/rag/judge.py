"""Judges. ``GeminiJudge`` is the LLM judge; ``HeuristicJudge`` is an offline, rule-based proxy used when no API is
reachable. Both return the same fields so results are comparable *within* a judge type but never across types."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

from .config import JUDGE_MODEL
from .evalset import NUM_RE, SEC_LIST_RE, extract_sections
from .textutil import NUMBER_WORDS, tokenize, word_count

WEIGHTS = {"correctness": 0.60, "citations": 0.25, "conciseness": 0.15}


def overall(correctness: float, citations: float, conciseness: float) -> float:
    """Weighted 0-10 score; correctness dominates because a wrong answer is the worst failure for an HR bot."""
    return round(10 * (WEIGHTS["correctness"] * correctness + WEIGHTS["citations"] * citations
                       + WEIGHTS["conciseness"] * conciseness) / 5, 2)


@dataclass
class Judgement:
    correctness: float
    citations: float
    conciseness: float
    justification: str
    judge_type: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    @property
    def score(self) -> float:
        return overall(self.correctness, self.citations, self.conciseness)


JUDGE_PROMPT = """You are a strict evaluator of a question-answering system over an HR policy manual.

QUESTION:
{question}

EXPECTED ANSWER (ground truth; it names the correct manual section(s)):
{expected}

SYSTEM RESPONSE:
{response}

Score each criterion with an integer from 0 to 5.

correctness - do the facts in the response match the expected answer (numbers, durations, conditions, who/when)?
  5 = every key fact correct; 3 = partly correct or missing a key element; 0 = wrong, contradictory or invented.
  If the expected answer says the manual does not specify something, a response that invents a value scores 0, and a
  response that correctly says it is not specified scores 5.
citations - does the response cite the section(s) named in the expected answer? A parent or child section counts.
  5 = all expected sections cited; 3 = some cited; 1 = only unrelated sections; 0 = no section cited when the expected
  answer names one. When the expected answer names no section, score 5 unless the response invents citations.
conciseness - is the response direct?
  5 = tight and to the point; 3 = noticeably wordy or includes irrelevant detail; 1 = rambling or a dump of passages.

Reply with JSON only: {{"correctness": int, "citations": int, "conciseness": int, "justification": "1-3 sentences naming the specific missing or wrong facts"}}"""


class GeminiJudge:
    judge_type = "gemini"

    def __init__(self, client=None, model: str = JUDGE_MODEL):
        self.model = model
        if client is None:
            from google import genai
            key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GOOGLE_API_KEY is not set (put it in .env)")
            client = genai.Client(api_key=key)
        self.client = client

    @staticmethod
    def parse(text: str) -> dict:
        text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
        m = re.search(r"\{.*\}", text, re.S)
        d = json.loads(m.group(0) if m else text)
        for k in WEIGHTS:
            d[k] = max(0, min(5, float(d[k])))
        d["justification"] = str(d.get("justification", "")).strip()
        return d

    def judge(self, question: str, expected: str, response: str) -> Judgement:
        from google.genai import types
        prompt = JUDGE_PROMPT.format(question=question, expected=expected, response=response)
        t0 = time.perf_counter()
        for attempt in range(6):
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"))
                d = self.parse(r.text or "")
                break
            except (json.JSONDecodeError, KeyError, ValueError):
                if attempt >= 2:
                    raise
            except Exception as e:
                if attempt == 5 or not any(s in str(e) for s in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                    raise
                time.sleep(2 ** attempt)
        u = getattr(r, "usage_metadata", None)
        return Judgement(d["correctness"], d["citations"], d["conciseness"], d["justification"], self.judge_type,
                         int(getattr(u, "prompt_token_count", 0) or 0),
                         int(getattr(u, "candidates_token_count", 0) or 0) + int(getattr(u, "thoughts_token_count", 0) or 0),
                         time.perf_counter() - t0)


# ---------------------------------------------------------------------------------------------------------------
_ABSTAIN = re.compile(r"(?i)not specified|not stated|does not specify|doesn't specify|no information|not mentioned|"
                      r"cannot find|can't find|not found in|never expands|neither is specified")
_REF_STRIP = re.compile(r"(?i)\(?\s*(?:sub-)?sections?\s*\d+(?:\.\d+)*(?:\s*(?:,|and|&|/)\s*\d+(?:\.\d+)*)*\s*\)?")
_GENERIC = {"manual", "staff", "member", "section", "gesci", "note", "also", "however", "example", "examples",
            "normal", "applies", "apply", "within", "provided", "which", "their", "there", "these"}
_UNIT = r"(?:working\s+)?(?:days?|weeks?|months?|years?|hours?|steps?|children|candidates|events|increments?|per)"
_NUMWORD_RE = re.compile(r"(?i)\b(" + "|".join(NUMBER_WORDS) + r")\b(?=\s+(?:\(\d+\)\s+)?" + _UNIT + ")")


def _numbers(text: str) -> set[str]:
    t = _REF_STRIP.sub(" ", text)
    nums = {n.replace(",", "") for n in re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", t)}
    nums |= {NUMBER_WORDS[m.group(1).lower()] for m in _NUMWORD_RE.finditer(t)}
    return nums


def _keywords(text: str) -> set[str]:
    t = _REF_STRIP.sub(" ", text)
    return {w for w in tokenize(t) if len(w) >= 4 and not w.isdigit() and w not in _GENERIC}


def context_recall(expected: str, context: str) -> float | None:
    """Chunking-agnostic retrieval check: share of the expected answer's key numbers/terms that appear anywhere in the
    retrieved context (None for questions whose answer is 'not in the manual'). Larger contexts score higher by
    construction, so always read it next to the context size."""
    if expected.strip().lower().startswith(("not specified", "neither is specified")):
        return None
    en, ek = _numbers(expected), _keywords(expected)
    cn, ck = _numbers(context), _keywords(context)
    kw = len(ek & ck) / len(ek) if ek else 1.0
    return 0.6 * (len(en & cn) / len(en)) + 0.4 * kw if en else kw


class HeuristicJudge:
    """Offline proxy: fact recall (numbers + key terms), citation overlap with the sections named in the expected
    answer, and a length-based conciseness score. It is deliberately simple and will under-score correct answers that
    are phrased differently, so treat its numbers as a *relative* signal between configurations, not as a grade."""

    judge_type = "heuristic"

    def judge(self, question: str, expected: str, response: str) -> Judgement:
        t0 = time.perf_counter()
        resp_abstains = bool(_ABSTAIN.search(response))
        pure_abstain = expected.strip().lower().startswith(("not specified", "neither is specified"))
        exp_nums, resp_nums = _numbers(expected), _numbers(response)
        exp_kw, resp_kw = _keywords(expected), _keywords(response)
        num_recall = len(exp_nums & resp_nums) / len(exp_nums) if exp_nums else None
        kw_recall = len(exp_kw & resp_kw) / len(exp_kw) if exp_kw else 1.0
        notes: list[str] = []

        if pure_abstain:
            correctness = 5.0 if resp_abstains else 0.0
            notes.append("manual has no answer; response " + ("correctly abstains" if resp_abstains else "answers anyway (likely wrong)"))
        else:
            frac = kw_recall if num_recall is None else 0.6 * num_recall + 0.4 * kw_recall
            if resp_abstains and not _ABSTAIN.search(expected):
                frac *= 0.3
                notes.append("response abstains but the manual does contain the answer")
            correctness = round(5 * frac * 2) / 2
            if exp_nums:
                miss = sorted(exp_nums - resp_nums, key=lambda x: float(x))
                notes.append(f"numeric facts matched {len(exp_nums & resp_nums)}/{len(exp_nums)}" + (f" (missing {', '.join(miss)})" if miss else ""))
            missing_kw = sorted(exp_kw - resp_kw)[:6]
            notes.append(f"key-term recall {kw_recall:.0%}" + (f" (missing: {', '.join(missing_kw)})" if missing_kw else ""))

        gold = extract_sections(expected)
        cited = extract_sections(response)
        if gold:
            hit = [g for g in gold if any(c == g or c.startswith(g + ".") or g.startswith(c + ".") for c in cited)]
            recall = len(hit) / len(gold)
            precise = [c for c in cited if any(c == g or c.startswith(g + ".") or g.startswith(c + ".") for g in gold)]
            precision = len(precise) / len(cited) if cited else 0.0
            citations = round(5 * (0.7 * recall + 0.3 * precision) * 2) / 2
            notes.append(f"cites {', '.join(cited) or 'nothing'}; expected {', '.join(gold)}")
        else:
            citations = 5.0 if (not cited or pure_abstain) else 3.0
            notes.append("no section expected" + ("; response cites " + ", ".join(cited) if cited else ""))

        ratio = word_count(response) / max(1, word_count(expected))
        conciseness = 5.0 if ratio <= 2.5 else 4.0 if ratio <= 4 else 3.0 if ratio <= 6 else 2.0 if ratio <= 9 else 1.0
        notes.append(f"response is {ratio:.1f}x the expected length")
        return Judgement(correctness, citations, conciseness, "; ".join(notes), self.judge_type,
                         latency_s=time.perf_counter() - t0)


def make_judge(kind: str, **kw):
    if kind == "heuristic":
        return HeuristicJudge()
    if kind == "gemini":
        return GeminiJudge(**kw)
    raise ValueError(f"unknown judge {kind!r}")
