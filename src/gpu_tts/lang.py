"""Tiny language detector (Dutch vs English) for agent speech. Defaults to English when unsure."""
from __future__ import annotations

import re

_NL = set("""de het een en van dat die dit is zijn was waren ik je jij u we wij ze zij hij niet geen wel maar ook als dan
voor met op aan bij uit naar over onder door om te er hier daar nog al wat wie waar hoe waarom omdat dus toch
hebben heeft had heb kan kunnen moet moeten wordt worden werd zal zullen mag mogen wil willen ga gaat gaan
alle alles niets iets veel meer minder heel erg zeer goed fout klopt juist antwoord vraag dank bedankt""".split())
_EN = set("""the a an and of that this is are was were i you he she it we they not no yes but also if then for with on at by
from to over under about here there still what who where how why because so though have has had can could must should
will would may might do does did all every nothing something much more less very right wrong correct answer question thanks
build tests test file files changed ran passed failed""".split())


def detect(text: str, default: str = "en") -> str:
    words = re.findall(r"[a-zA-ZÀ-ÿ']+", text.lower())
    if not words:
        return default
    nl = sum(1 for w in words if w in _NL)
    en = sum(1 for w in words if w in _EN)
    if nl == en:
        return default
    return "nl" if nl > en else "en"
