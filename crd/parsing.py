"""Parse teacher and judge outputs."""
from __future__ import annotations

import re

_TAG = r"<{0}>\s*(.*?)\s*(?:</{0}>|$)"
_VERDICT = re.compile(r"Verdict:\s*\[?\s*(ACCEPT_WITH_MINOR_FIXES|NEEDS_MAJOR_REVISION|REJECT_AND_REDO)")
_SCORE = re.compile(r"Score\s*:\s*\[?\s*(-?\d+(?:\.\d+)?)")
_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def tag(text: str, name: str) -> str | None:
    m = re.search(_TAG.format(name), text or "", re.S)
    return m.group(1).strip() if m else None


def parse_teacher_output(text: str) -> dict:
    """Split a teacher reply into review / think / answer.

    If the <think> tag is missing, everything outside <review> and <answer> is used as the reasoning.
    """
    text = text or ""
    review = tag(text, "review")
    answer = tag(text, "answer")
    think = tag(text, "think")
    if think is None:
        rest = re.sub(r"<review>.*?(</review>|$)", "", text, flags=re.S)
        rest = re.sub(r"<answer>.*?(</answer>|$)", "", rest, flags=re.S)
        think = rest.strip()
    verdict = None
    if review:
        m = _VERDICT.search(review)
        verdict = m.group(1) if m else None
    return {"review": review, "think": think, "answer": answer, "verdict": verdict}


def chain_text(think: str, answer: str | None) -> str:
    """Canonical chain text used for peers, judging and training."""
    body = f"<think>\n{think.strip()}\n</think>"
    if answer:
        body += f"\n\n<answer>\n{answer.strip()}\n</answer>"
    return body


def parse_judge_score(text: str) -> float | None:
    m = _SCORE.search(text or "")
    if not m:
        return None
    return min(10.0, max(0.0, float(m.group(1))))


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}) with balanced braces."""
    text = text or ""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip()
    return None


def extract_final_answer(answer: str | None, think: str = "") -> str | None:
    """Final answer string: boxed content if present, else the <answer> text."""
    for src in (answer, think):
        b = last_boxed(src or "")
        if b is not None:
            return b
    return answer.strip() if answer else None


def extract_code(text: str | None) -> str | None:
    blocks = _CODE_BLOCK.findall(text or "")
    return blocks[-1].strip() if blocks else None
