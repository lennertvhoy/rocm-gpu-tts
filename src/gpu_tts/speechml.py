"""SpeechML: an SSML subset plus plain-text shorthands, compiled to a flat list of speech items.

Accepted input
  * plain text (optionally with the shorthands below)
  * an XML document starting with <speak ...>

Supported elements (everything else is ignored, its text is still spoken)
  <speak lang= voice= style= rate= volume=>   root, sets defaults        (also xml:lang)
  <p> <s>                                     paragraph / sentence boundary (pause after <p>)
  <break time="500ms|2s|2" strength="weak|medium|strong|x-strong"/>      silence
  <sub alias="spoken form">written form</sub>  pronounce the alias (not normalised further)
  <say-as interpret-as="cardinal|ordinal|digits|characters|spell-out|date|time|verbatim" format="dmy|mdy|ymd">
  <lang xml:lang="nl|en">                     switch language (and that language's default voice)
  <voice name="nl-male|en-female|...">        switch to a stored reference voice
  <prosody rate="slow|fast|0.9|90%" volume="soft|loud|+3dB" style="(warm, calm tone)">
                                               style is a VoxCPM voice-design description
  <emphasis> <phoneme>                         accepted for compatibility; text is spoken as written
  <mark name="Chapter title"/>                 chapter marker (used by tts-render for mp3 chapters)

Shorthands (plain text and inside <speak>)
  [pauze 2] [pause 800ms]        silence
  [hoofdstuk Naam] [chapter Name] [mark Name]   chapter marker
  lines starting with '#'        comments (only when comments=True, i.e. for script files)
  blank line                     paragraph break
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Optional
from xml.sax.saxutils import escape

from . import config
from .lang import detect
from .normalize import normalize


@dataclass
class Say:
    text: str
    lang: str = "en"
    voice: Optional[str] = None
    style: Optional[str] = None
    volume_db: float = 0.0
    rate: float = 1.0


@dataclass
class Pause:
    seconds: float


@dataclass
class Mark:
    name: str


Item = Say | Pause | Mark

KNOWN_TAGS = "speak|break|p|s|sub|say-as|lang|voice|prosody|emphasis|mark|phoneme"
_RATE = {"x-slow": 0.6, "slow": 0.8, "medium": 1.0, "fast": 1.2, "x-fast": 1.4}
_STRENGTH = {"none": 0.0, "x-weak": 0.1, "weak": 0.25, "medium": 0.5, "strong": 0.9, "x-strong": 1.4}
_VOLUME = {"silent": -60.0, "x-soft": -12.0, "soft": -6.0, "medium": 0.0, "loud": 4.0, "x-loud": 8.0}


# ----------------------------------------------------------------------------- lexicon
_lex_cache: dict = {}


def load_lexicon() -> list[tuple[str, re.Pattern, str]]:
    """Rows 'lang<TAB>word<TAB>replacement'; lang '*' applies to every language. Word matches as a whole word."""
    path = config.LEXICON_FILE
    key = (str(path), path.stat().st_mtime if path.exists() else 0)
    if key in _lex_cache:
        return _lex_cache[key]
    rows: list = []
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            parts = ln.split("\t")
            if len(parts) < 3:
                continue
            lang, word, rep = parts[0].strip(), parts[1], parts[2]
            rows.append((lang, re.compile(r"(?<![\w-])" + re.escape(word) + r"(?![\w-])"), rep))
    _lex_cache.clear()
    _lex_cache[key] = rows
    return rows


def apply_lexicon(text: str, lang: str) -> str:
    for l, pat, rep in load_lexicon():
        if l in ("*", lang):
            text = pat.sub(rep, text)
    return text


# ----------------------------------------------------------------------------- helpers
def parse_time(v: str | None) -> float:
    if not v:
        return 0.0
    m = re.fullmatch(r"\s*([\d.]+)\s*(ms|s)?\s*", v)
    if not m:
        return 0.0
    n = float(m.group(1))
    return n / 1000.0 if m.group(2) == "ms" else n


def parse_rate(v: str | None) -> float:
    if not v:
        return 1.0
    v = v.strip().lower()
    if v in _RATE:
        return _RATE[v]
    try:
        if v.endswith("%"):
            x = float(v[:-1])
            return (1 + x / 100.0) if v[0] in "+-" else x / 100.0
        return max(0.4, min(2.0, float(v)))
    except ValueError:
        return 1.0


def parse_volume(v: str | None) -> float:
    if not v:
        return 0.0
    v = v.strip().lower()
    if v in _VOLUME:
        return _VOLUME[v]
    m = re.fullmatch(r"([+-]?[\d.]+)\s*db", v)
    return float(m.group(1)) if m else 0.0


def _spell(text: str) -> str:
    return "-".join(c for c in text if not c.isspace())


def _say_as(kind: str, fmt: str | None, text: str, lang: str) -> str:
    t = text.strip()
    kind = (kind or "").lower()
    if kind in ("characters", "spell-out", "spell", "letters"):
        return _spell(t)
    if kind in ("digits", "telephone"):
        from num2words import num2words
        return " ".join(num2words(int(c), lang=lang) if c.isdigit() else c for c in t if not c.isspace())
    if kind == "cardinal":
        return normalize(t, lang)
    if kind == "ordinal":
        from num2words import num2words
        try:
            return num2words(int(re.sub(r"\D", "", t)), lang=lang, to="ordinal")
        except Exception:
            return t
    if kind == "date":
        m = re.fullmatch(r"(\d{1,4})[-/.](\d{1,2})[-/.](\d{1,4})", t)
        if m:
            a, b, c = (int(x) for x in m.groups())
            f = (fmt or ("dmy" if lang == "nl" else "mdy")).lower()
            d, mo, y = {"dmy": (a, b, c), "mdy": (b, a, c), "ymd": (c, b, a)}.get(f, (a, b, c))
            return normalize(f"{y:04d}-{mo:02d}-{d:02d}", lang)
        return normalize(t, lang)
    if kind == "time":
        return normalize(t, lang)
    return t  # verbatim / unknown


# ----------------------------------------------------------------------------- builder
@dataclass(frozen=True)
class _State:
    lang: str
    voice: Optional[str] = None
    style: Optional[str] = None
    volume_db: float = 0.0
    rate: float = 1.0


class _Builder:
    def __init__(self, normalise: bool = True):
        self.items: list[Item] = []
        self.parts: list[tuple[str, bool]] = []     # (text, literal)
        self.state: Optional[_State] = None
        self.normalise = normalise

    def text(self, s: str, st: _State, literal: bool = False) -> None:
        if not s:
            return
        if self.state is not None and st != self.state:
            self.flush()
        self.state = st
        self.parts.append((s, literal))

    def flush(self) -> None:
        if not self.parts or self.state is None:
            self.parts = []
            return
        st = self.state
        out = []
        for s, literal in self.parts:
            if literal or not self.normalise:
                out.append(s)
            else:
                out.append(normalize(apply_lexicon(s, st.lang), st.lang))
        text = re.sub(r"[ \t]+", " ", "".join(out))
        text = re.sub(r" *\n *", "\n", text).strip()
        if text:
            self.items.append(Say(text, st.lang, st.voice, st.style, st.volume_db, st.rate))
        self.parts = []

    def add(self, item: Item) -> None:
        self.flush()
        self.items.append(item)


def _tag(el: ET.Element) -> str:
    return el.tag.split("}")[-1].lower()


def _attr(el: ET.Element, *names: str) -> Optional[str]:
    for k, v in el.attrib.items():
        if k.split("}")[-1].lower() in names:
            return v
    return None


def _walk(el: ET.Element, st: _State, b: _Builder, para_pause: float) -> None:
    tag = _tag(el)
    new = st
    if tag in ("speak", "lang", "voice", "prosody"):
        lang = _attr(el, "lang")
        if lang:
            new = replace(new, lang=lang.split("-")[0].lower(), voice=None if tag != "speak" else new.voice)
        v = _attr(el, "voice", "name") if tag in ("speak", "voice") else None
        if v:
            new = replace(new, voice=v)
        if _attr(el, "style"):
            new = replace(new, style=_attr(el, "style").strip().strip("()"))
        if _attr(el, "rate"):
            new = replace(new, rate=new.rate * parse_rate(_attr(el, "rate")))
        if _attr(el, "volume"):
            new = replace(new, volume_db=new.volume_db + parse_volume(_attr(el, "volume")))
    if tag == "break":
        t = parse_time(_attr(el, "time"))
        if not t:
            t = _STRENGTH.get((_attr(el, "strength") or "medium").lower(), 0.5)
        b.add(Pause(t))
        return
    if tag == "mark":
        n = _attr(el, "name")
        if n:
            b.add(Mark(n))
        return
    if tag == "sub":
        alias = _attr(el, "alias")
        b.text(alias if alias is not None else "".join(el.itertext()), st, literal=True)
        return
    if tag == "say-as":
        spoken = _say_as(_attr(el, "interpret-as", "interpretas") or "", _attr(el, "format"), "".join(el.itertext()), st.lang)
        b.text(spoken, st, literal=True)
        return
    if el.text:
        b.text(el.text, new)
    for child in el:
        _walk(child, new, b, para_pause)
        if child.tail:
            b.text(child.tail, new)
    if tag == "p":
        b.add(Pause(para_pause))
    elif tag == "s":
        b.add(Pause(0.15))


def _plain_to_xml(t: str) -> str:
    t = re.sub(r"\[(?:pauze|pause)\s+([\d.]+)\s*(ms|s)?\s*\]", lambda m: f'<break time="{m.group(1)}{m.group(2) or "s"}"/>', t, flags=re.I)
    t = re.sub(r"\[(?:hoofdstuk|chapter|mark)\s+([^\]]+)\]", lambda m: f'<mark name="{escape(m.group(1).strip(), {chr(34): "&quot;"})}"/>', t, flags=re.I)
    t = re.sub(r"&(?!(?:amp|lt|gt|quot|apos|#\d+);)", "&amp;", t)
    t = re.sub(rf"<(?!/?(?:{KNOWN_TAGS})\b)", "&lt;", t)
    return "<speak>" + t + "</speak>"


def parse(text: str, default_lang: Optional[str] = None, *, comments: bool = False, normalise: bool = True,
          para_pause: float = 0.55) -> list[Item]:
    """Compile SpeechML (or plain text) into Say / Pause / Mark items."""
    src = text
    if comments:
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
    stripped = src.lstrip()
    if stripped.startswith("<speak") or stripped.startswith("<?xml"):
        xml = re.sub(r"&(?!(?:amp|lt|gt|quot|apos|#\d+);)", "&amp;", src)
        xml = re.sub(r"\[(?:pauze|pause)\s+([\d.]+)\s*(ms|s)?\s*\]", lambda m: f'<break time="{m.group(1)}{m.group(2) or "s"}"/>', xml, flags=re.I)
        xml = re.sub(r"\[(?:hoofdstuk|chapter|mark)\s+([^\]]+)\]", lambda m: f'<mark name="{escape(m.group(1).strip(), {chr(34): "&quot;"})}"/>', xml, flags=re.I)
    else:
        xml = _plain_to_xml(src)
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        root = ET.fromstring(_plain_to_xml(re.sub(r"<[^>]*>", " ", src)))
    lang = default_lang or _attr(root, "lang") or detect("".join(root.itertext()))
    st = _State(lang=lang.split("-")[0].lower())
    b = _Builder(normalise=normalise)
    _walk(root, st, b, para_pause)
    b.flush()
    # drop leading/trailing/duplicate pauses
    items: list[Item] = []
    for it in b.items:
        if isinstance(it, Pause) and (not items or isinstance(items[-1], Pause)):
            if items and isinstance(items[-1], Pause):
                items[-1].seconds = max(items[-1].seconds, it.seconds)
            continue
        items.append(it)
    while items and isinstance(items[-1], Pause):
        items.pop()
    return items


# ----------------------------------------------------------------------------- chunking
_SENT = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-ZÀ-Ý0-9])")


def split_sentences(par: str) -> list[str]:
    par = re.sub(r"\s*\n\s*", " ", par.strip())
    if not par:
        return []
    return [s.strip() for s in _SENT.split(par) if s.strip()]


def _split_long(s: str, limit: int) -> list[str]:
    if len(s) <= limit:
        return [s]
    for sep in ("; ", ": ", ", ", " – ", " - ", " "):
        mid = len(s) // 2
        idx = [m.start() for m in re.finditer(re.escape(sep), s)]
        if not idx:
            continue
        i = min(idx, key=lambda k: abs(k - mid))
        left, right = s[: i + len(sep)].strip(), s[i + len(sep):].strip()
        if left and right:
            return _split_long(left, limit) + _split_long(right, limit)
    return [s]


def chunk(text: str, max_chars: int = 230, gap_sentence: float = 0.10, gap_paragraph: float = 0.55) -> list[tuple[str, str | float]]:
    """Split a Say text into [('text', str) | ('pause', seconds)] with sentence-sized chunks."""
    out: list[tuple[str, str | float]] = []
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    for pi, par in enumerate(paragraphs):
        sents: list[str] = []
        for s in split_sentences(par):
            sents.extend(_split_long(s, max_chars))
        # merge very short neighbours so we don't synthesise two-word chunks
        merged: list[str] = []
        for s in sents:
            if merged and (len(merged[-1]) < 28 or len(s) < 18) and len(merged[-1]) + len(s) + 1 <= max_chars:
                merged[-1] += " " + s
            else:
                merged.append(s)
        for si, s in enumerate(merged):
            out.append(("text", s))
            if si < len(merged) - 1 and gap_sentence:
                out.append(("pause", gap_sentence))
        if pi < len(paragraphs) - 1:
            out.append(("pause", gap_paragraph))
    return out
