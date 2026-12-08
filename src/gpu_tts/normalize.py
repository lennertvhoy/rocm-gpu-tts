"""Text clean-up and normalisation for speech (Dutch and English).

`clean_markdown` turns agent output (markdown, code, URLs, emoji) into plain speakable prose.
`normalize` expands numbers, percentages, units, dates, currency and symbols into words.
Both are conservative: when unsure, leave the text alone.
"""
from __future__ import annotations

import re

from num2words import num2words

from .clean import clean_markdown  # noqa: F401  (re-export)

# ----------------------------------------------------------------------------- words
_SUP = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁻": "-"}
_SUPRE = re.compile("[" + "".join(_SUP) + "]+")

MONTHS = {
    "nl": ["januari", "februari", "maart", "april", "mei", "juni", "juli", "augustus", "september", "oktober", "november", "december"],
    "en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"],
}
UNITS = {
    "nl": {"kB": "kilobyte", "MB": "megabyte", "GB": "gigabyte", "TB": "terabyte", "PB": "petabyte", "KiB": "kibibyte", "MiB": "mebibyte",
           "GiB": "gibibyte", "kHz": "kilohertz", "MHz": "megahertz", "GHz": "gigahertz", "Hz": "hertz", "ms": "milliseconden",
           "µs": "microseconden", "ns": "nanoseconden", "mK": "millikelvin", "K": "kelvin", "km": "kilometer", "cm": "centimeter",
           "mm": "millimeter", "kg": "kilogram", "mA": "milliampère", "kW": "kilowatt", "W": "watt", "V": "volt", "px": "pixels",
           "fps": "beelden per seconde", "Mbps": "megabit per seconde", "Gbps": "gigabit per seconde"},
    "en": {"kB": "kilobytes", "MB": "megabytes", "GB": "gigabytes", "TB": "terabytes", "PB": "petabytes", "KiB": "kibibytes", "MiB": "mebibytes",
           "GiB": "gibibytes", "kHz": "kilohertz", "MHz": "megahertz", "GHz": "gigahertz", "Hz": "hertz", "ms": "milliseconds",
           "µs": "microseconds", "ns": "nanoseconds", "mK": "millikelvin", "K": "kelvin", "km": "kilometers", "cm": "centimeters",
           "mm": "millimeters", "kg": "kilograms", "mA": "milliamps", "kW": "kilowatts", "W": "watts", "V": "volts", "px": "pixels",
           "fps": "frames per second", "Mbps": "megabits per second", "Gbps": "gigabits per second"},
}
_UNIT_RE = "|".join(sorted(map(re.escape, UNITS["en"]), key=len, reverse=True))
CURRENCY = {"nl": {"€": "euro", "£": "pond", "$": "dollar"}, "en": {"€": "euros", "£": "pounds", "$": "dollars"}}
SYMBOLS = {
    "nl": {"×": " keer ", "÷": " gedeeld door ", "±": " plus of min ", "≈": " ongeveer ", "≤": " kleiner of gelijk aan ", "≥": " groter of gelijk aan ",
           "→": ", ", "←": ", ", "&": " en ", "°C": " graden Celsius", "°": " graden", "µ": "micro", "…": "..."},
    "en": {"×": " times ", "÷": " divided by ", "±": " plus or minus ", "≈": " approximately ", "≤": " less than or equal to ", "≥": " greater than or equal to ",
           "→": ", ", "←": ", ", "&": " and ", "°C": " degrees Celsius", "°": " degrees", "µ": "micro", "…": "..."},
}
_NUM = r"\d+(?:[.,]\d+)?"


def _cardinal(n: int | float, lang: str) -> str:
    try:
        return num2words(n, lang=lang)
    except Exception:
        return str(n)


def _year(n: int, lang: str) -> str:
    if lang == "en":
        try:
            return num2words(n, lang="en", to="year")
        except Exception:
            return str(n)
    if 1100 <= n <= 1999:
        h, r = divmod(n, 100)
        return f"{_cardinal(h, 'nl')}honderd" + (f" {_cardinal(r, 'nl')}" if r else "")
    if 2000 <= n <= 2099:
        r = n - 2000
        return "tweeduizend" + (f" {_cardinal(r, 'nl')}" if r else "")
    return _cardinal(n, "nl")


def _decimal(s: str, lang: str) -> str:
    """'12,5' (nl) or '12.5' (en) -> words. nl: up to two decimals are read as one number."""
    sep = "," if lang == "nl" else "."
    ip, _, fp = s.partition(sep)
    neg = ""
    word_point = "komma" if lang == "nl" else "point"
    out = _cardinal(int(ip), lang)
    if fp:
        if lang == "nl" and len(fp) <= 2 and not fp.startswith("0"):
            out += f" {word_point} {_cardinal(int(fp), 'nl')}"
        else:
            digits = " ".join(_cardinal(int(d), lang) for d in fp)
            out += f" {word_point} {digits}"
    return neg + out


def _to_words(num: str, lang: str) -> str:
    num = num.strip()
    if lang == "nl" and "." in num:
        num = num.replace(".", ",")
    elif lang == "en" and "," in num:
        num = num.replace(",", ".")
    if ("," in num and lang == "nl") or ("." in num and lang == "en"):
        return _decimal(num, lang)
    return _cardinal(int(num), lang)


_YEAR_BEFORE = {
    "nl": {"in", "sinds", "vanaf", "rond", "anno", "begin", "eind", "medio", "circa", "tot", "van", "na", "jaar", "uit", "voor", "tegen", "sedert"},
    "en": {"in", "since", "until", "from", "around", "circa", "by", "year", "during", "before", "after", "of", "through", "till"},
}
_STRICT_YEAR_WORDS = {"tot", "van", "na", "voor", "tegen", "uit", "until", "from", "by", "before", "after", "of", "through", "till"}


def normalize(text: str, lang: str = "nl") -> str:
    """Normalise text for speech. Leading and trailing whitespace is preserved (callers concatenate fragments)."""
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    return lead + _normalize(text.strip(), lang) + trail


def _normalize(text: str, lang: str) -> str:
    lang = lang if lang in ("nl", "en") else "en"
    t = text

    # superscripts and carets: 10^25, 10²⁵, cos², x^2
    def _sup(m: re.Match) -> str:
        digits = "".join(_SUP[c] for c in m.group(0))
        return "^" + digits
    t = _SUPRE.sub(_sup, t)
    pw = "tot de macht" if lang == "nl" else "to the power of"
    t = re.sub(r"(\d+)\s*\^\s*(-?\d+)", lambda m: f"{m.group(1)} {pw} {_cardinal(int(m.group(2)), lang) if int(m.group(2)) >= 0 else ('min ' if lang == 'nl' else 'minus ') + _cardinal(-int(m.group(2)), lang)}", t)
    t = re.sub(r"([A-Za-z])\^2\b", lambda m: m.group(1) + (" kwadraat" if lang == "nl" else " squared"), t)
    t = re.sub(r"([A-Za-z])\^3\b", lambda m: m.group(1) + (" tot de derde macht" if lang == "nl" else " cubed"), t)

    # currency
    def _cur(m: re.Match) -> str:
        return f"{_to_words(m.group('n'), lang)} {CURRENCY[lang][m.group('c')]}"
    t = re.sub(r"(?P<c>[€£$])\s?(?P<n>" + _NUM + r")(?![\w.])", _cur, t)

    # percent and degrees
    pct = "procent" if lang == "nl" else "percent"
    t = re.sub(r"(" + _NUM + r")\s?%", lambda m: f"{_to_words(m.group(1), lang)} {pct}", t)
    t = re.sub(r"(" + _NUM + r")\s?°C", lambda m: f"{_to_words(m.group(1), lang)} {'graden Celsius' if lang == 'nl' else 'degrees Celsius'}", t)
    t = re.sub(r"(" + _NUM + r")\s?°", lambda m: f"{_to_words(m.group(1), lang)} {'graden' if lang == 'nl' else 'degrees'}", t)

    # dates: 17-10-2026 / 17/10/2026 (nl: dmy) and 2026-10-17 (iso), and "17 oktober 2026"
    def _month(i: int) -> str:
        return MONTHS[lang][i - 1] if 1 <= i <= 12 else str(i)
    t = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", lambda m: f"{_cardinal(int(m.group(3)), lang)} {_month(int(m.group(2)))} {_year(int(m.group(1)), lang)}", t)
    if lang == "nl":
        t = re.sub(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b", lambda m: f"{_cardinal(int(m.group(1)), 'nl')} {_month(int(m.group(2)))} {_year(int(m.group(3)), 'nl')}", t)
    mon_re = "|".join(MONTHS[lang])
    t = re.sub(r"\b(\d{1,2})\s+(" + mon_re + r")\s+(\d{4})\b", lambda m: f"{_cardinal(int(m.group(1)), lang)} {m.group(2)} {_year(int(m.group(3)), lang)}", t, flags=re.I)

    # time 14:30
    def _time(m: re.Match) -> str:
        h, mi = int(m.group(1)), int(m.group(2))
        if lang == "nl":
            return f"{_cardinal(h, 'nl')} uur" + (f" {_cardinal(mi, 'nl')}" if mi else "")
        return f"{_cardinal(h, 'en')}" + (f" {_cardinal(mi, 'en')}" if mi else " o'clock")
    t = re.sub(r"\b([01]?\d|2[0-3]):([0-5]\d)\b(?!:)", _time, t)

    # thousands separators
    if lang == "nl":
        t = re.sub(r"\b\d{1,3}(?:\.\d{3})+(?![\d.])(?!,\d)", lambda m: m.group(0).replace(".", ""), t)
    else:
        t = re.sub(r"\b\d{1,3}(?:,\d{3})+(?![\d,])", lambda m: m.group(0).replace(",", ""), t)

    # ranges 2022–2025 / 5-10
    to_word = "tot" if lang == "nl" else "to"
    t = re.sub(r"\b(\d{1,4})\s?[–—]\s?(\d{1,4})\b", lambda m: f"{m.group(1)} {to_word} {m.group(2)}", t)

    # number + unit
    def _unit(m: re.Match) -> str:
        num = m.group("n")
        unit = UNITS[lang][m.group("u")]
        val = _to_words(num, lang)
        if num in ("1", "1,0", "1.0") and unit.endswith("s") and lang == "en" and m.group("u") not in ("ms", "µs", "ns"):
            unit = unit[:-1]
        return f"{val} {unit}"
    t = re.sub(r"(?<![\w.])(?P<n>" + _NUM + r")\s?(?P<u>" + _UNIT_RE + r")\b(?![\w])", _unit, t)

    # symbols
    for sym, word in sorted(SYMBOLS[lang].items(), key=lambda kv: -len(kv[0])):
        t = t.replace(sym, word)
    eq = "is gelijk aan" if lang == "nl" else "equals"
    t = re.sub(r"\s=\s", f" {eq} ", t)
    t = re.sub(r"(?<=\d)\s?\+\s?(?=\d)", " plus " if lang == "nl" else " plus ", t)
    minus = "min" if lang == "nl" else "minus"
    t = re.sub(r"(?<![\w])[−-](?=\d)", f"{minus} ", t)
    t = t.replace("−", f" {minus} ")

    # years (conservative) and other numbers
    ybefore = _YEAR_BEFORE[lang]

    def _num(m: re.Match) -> str:
        s = m.group(0)
        pre = t_words_before(m)
        if re.fullmatch(r"\d{4}", s):
            n = int(s)
            if pre in ybefore and ((1500 <= n <= 2099) if pre in _STRICT_YEAR_WORDS else (1000 <= n <= 2099)):
                return _year(n, lang)
        try:
            return _to_words(s, lang)
        except Exception:
            return s

    def t_words_before(m: re.Match) -> str:
        head = m.string[: m.start()].rstrip()
        mm = re.search(r"([A-Za-zÀ-ÿ]+)$", head)
        return mm.group(1).lower() if mm else ""

    t = re.sub(r"(?<![\w.,])\d+(?:[.,]\d+)?(?![\w]|[.,]\d)", _num, t)
    t = re.sub(r"\s+,", ",", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()
