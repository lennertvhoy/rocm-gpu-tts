"""Markdown/code/URL clean-up for agent output (stdlib only, used by the thin client)."""
from __future__ import annotations

import re

_FENCE = re.compile(r"(^|\n)[ \t]*(```|~~~).*?(\n[ \t]*\2[^\n]*|$)", re.S)
_URL = re.compile(r"https?://[^\s)>\]]+|www\.[^\s)>\]]+")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF⬀-⯿️‍]")


_TRAILING_MARKS = re.compile(r"^(.*?)((?:[ \t]*\[(?:pauze|pause|hoofdstuk|chapter|mark)\b[^\]]*\])+)$", re.I)


def clean_markdown(text: str, lang: str = "en") -> str:
    link_word = "link"
    t = _FENCE.sub("\n", text)
    t = re.sub(r"\[([^\]]+)\]\((?:[^)]+)\)", r"\1", t)          # [text](url) -> text
    t = _URL.sub(link_word, t)
    t = _EMAIL.sub("e-mailadres" if lang == "nl" else "email address", t)
    t = re.sub(r"`([^`\n]+)`", r"\1", t)                         # inline code: keep the words
    t = re.sub(r"^[ \t]{0,3}#{1,6}[ \t]*", "", t, flags=re.M)          # headings
    t = re.sub(r"^[ \t]*[-*+•][ \t]+", "", t, flags=re.M)               # bullets
    t = re.sub(r"^[ \t]*\d+[.)][ \t]+", "", t, flags=re.M)              # numbered list markers
    t = re.sub(r"^[ \t]*>[ \t]?", "", t, flags=re.M)                    # quotes
    t = re.sub(r"^[ \t]*\|?[-:| ]{3,}\|?[ \t]*$", "", t, flags=re.M)    # table rules
    t = re.sub(r"^[ \t]*\|[ \t]*(.*?)[ \t]*\|?[ \t]*$", lambda m: m.group(1).replace("|", ", "), t, flags=re.M)
    t = t.replace("|", ", ")
    t = re.sub(r"(\*\*|__|\*|~~)", "", t)
    t = re.sub(r"<[^>\n]{1,80}>", " ", t) if "<speak" not in t else t
    t = _EMOJI.sub("", t)
    lines = []
    for ln in t.splitlines():
        ln = ln.strip()
        if not ln:
            lines.append("")
            continue
        m = _TRAILING_MARKS.match(ln)           # keep [pause]/[hoofdstuk] markers after the sentence punctuation
        body, marks = (m.group(1), m.group(2)) if m else (ln, "")
        if body and body[-1] not in ".!?:;…,":
            body += "."
        lines.append(body + marks)
    t = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


