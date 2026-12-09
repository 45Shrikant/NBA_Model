"""Turn entity surface text into the normalized values the dataset uses, and a rule-based
fallback extractor (gazetteers + regex) for when the NER model is not available.

Normalized values (same as src/slots.py samplers):
  budget        int rupees            "45k" -> 45000, "1.5 lakh" -> 150000
  duration      int days              "4 nights" -> 5, "a week" -> 7
  travel_dates  str                   "December", "December 20", "December (late)", "December 10-15",
                                      "NEXT_MONTH", "Diwali", ...
  destination   canonical name or "STYLE:<STYLE>"
  activities    canonical activity name
  accommodation canonical accommodation code (e.g. BEACH_RESORT)
"""
from __future__ import annotations

import re
from functools import lru_cache

from src.slots import (FESTIVALS, GROUP_PHRASES, MONTHS, NUM_WORDS, STYLES, accommodations, activities,
                       destinations, motivations)

WORD_NUM = {v: k for k, v in NUM_WORDS.items()}
WORD_NUM.update({"a": 1, "an": 1, "couple of": 2, "few": 3})
MONTH_LOOKUP = {}
for _m in MONTHS:
    MONTH_LOOKUP[_m.lower()] = _m
    MONTH_LOOKUP[_m[:3].lower()] = _m
MONTH_LOOKUP["sept"] = "September"
MONTH_RE = r"(?:january|february|march|april|may|june|july|august|september|october|november|december|" \
           r"jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)"


# ----------------------------------------------------------------------------- surface lookups
@lru_cache(maxsize=None)
def _surface_index() -> dict[str, dict[str, str]]:
    """slot -> {lowercase surface form: normalized value}."""
    dest = {}
    for d in destinations():
        dest[d["canonical"].lower()] = d["canonical"]
        for a in d["aliases"]:
            dest[a.lower()] = d["canonical"]
    for style, forms in STYLES.items():
        for f in forms:
            dest[f.lower()] = f"STYLE:{style}"
            dest[re.sub(r"^(a|an|the) ", "", f.lower())] = f"STYLE:{style}"
    act = {}
    for canon, forms in activities().items():
        act[canon.lower()] = canon
        for f in forms:
            act[f.lower()] = canon
    acc = {}
    for canon, forms in accommodations().items():
        for f in forms:
            acc[f.lower()] = canon
    return {"destination": dest, "preferred_activities": act, "accommodation_preference": acc}


@lru_cache(maxsize=None)
def _surface_regex(slot: str) -> re.Pattern:
    forms = sorted(_surface_index()[slot], key=len, reverse=True)
    return re.compile(r"(?<![\w])(" + "|".join(re.escape(f) for f in forms) + r")(?![\w])", re.I)


def _lookup(slot: str, text: str):
    t = re.sub(r"\s+", " ", text.lower().strip(" .,!?"))
    idx = _surface_index()[slot]
    if t in idx:
        return idx[t]
    m = _surface_regex(slot).search(t)
    return idx[m.group(1).lower()] if m else None


# ----------------------------------------------------------------------------- budget
def parse_budget(text: str) -> int | None:
    t = text.lower().replace(",", "").replace("₹", " ").replace("rs.", " ").replace("rs", " ")
    t = t.replace("inr", " ")
    nums = re.findall(r"(\d+(?:\.\d+)?)\s*(lakhs?|lacs?|l\b|k\b|thousand)?", t)
    vals = []
    for n, unit in nums:
        v = float(n)
        if unit.startswith(("lakh", "lac")) or unit == "l":
            v *= 100000
        elif unit in ("k", "thousand"):
            v *= 1000
        vals.append(v)
    if not vals:
        return None
    # "40-50k": the unit belongs to both numbers -> scale the bare first one
    if len(vals) >= 2 and vals[0] < 1000 <= vals[-1]:
        vals[0] *= vals[-1] / float(nums[-1][0] or 1)
    v = int(max(vals))
    return v if v >= 1000 else None


# ----------------------------------------------------------------------------- duration
def parse_duration(text: str) -> int | None:
    t = text.lower()
    if "long weekend" in t:
        return 3
    if "weekend" in t:
        return 2
    m = re.search(r"(\d+)\s*d\s*/\s*(\d+)\s*n", t)
    if m:
        return int(m.group(1))
    for w, n in sorted(WORD_NUM.items(), key=lambda kv: -len(kv[0])):
        t = re.sub(rf"\b{w}\b", str(n), t)
    m = re.search(r"(\d+)\s*(?:weeks?)\b", t)
    if m:
        return int(m.group(1)) * 7
    if re.search(r"\bweek\b", t):
        return 7
    m = re.search(r"(\d+)\s*(?:days?|d)\b", t)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)\s*nights?\b", t)
    if m:
        return int(m.group(1)) + 1
    return None


# ----------------------------------------------------------------------------- dates
def parse_dates(text: str) -> str | None:
    t = text.lower().strip()
    for fest, forms in FESTIVALS.items():
        if any(re.search(rf"\b{re.escape(f.lower())}\b", t) for f in forms):
            return fest
    if "next month" in t:
        return "NEXT_MONTH"
    if re.search(r"\b(next|coming) week\b", t):
        return "NEXT_WEEK"
    if re.search(r"\b(this|coming) weekend\b", t):
        return "THIS_WEEKEND"
    m = re.search(MONTH_RE, t)
    if not m:
        return None
    month = MONTH_LOOKUP[m.group(0)]
    rng = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s*(?:-|to)\s*(\d{1,2})(?:st|nd|rd|th)?", t)
    if rng:
        return f"{month} {int(rng.group(1))}-{int(rng.group(2))}"
    if re.search(r"\b(end|late|last week)\b", t):
        return f"{month} (late)"
    if re.search(r"\b(early|start|beginning|first week|1st week)\b", t):
        return f"{month} (early)"
    day = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", t)
    if day and 1 <= int(day.group(1)) <= 31:
        return f"{month} {int(day.group(1))}"
    return month


# ----------------------------------------------------------------------------- public API
def normalize(slot: str, text: str):
    """Surface text of one entity -> normalized value (falls back to the cleaned text)."""
    clean = text.strip(" .,!?")
    if slot == "budget":
        return parse_budget(clean) or clean
    if slot == "duration":
        return parse_duration(clean) or clean
    if slot == "travel_dates":
        return parse_dates(clean) or clean
    if slot in ("destination", "preferred_activities", "accommodation_preference"):
        v = _lookup(slot, clean)
        return v or (clean.title() if slot == "destination" else clean.lower())
    return clean


BUDGET_RE = re.compile(
    r"(?:(?:₹|rs\.?|inr)\s*)?\d[\d,]*(?:\.\d+)?\s*(?:-\s*\d[\d,]*\s*)?(?:lakhs?|lacs?|l\b|k\b|thousand)"
    r"|(?:₹|rs\.?|inr)\s*\d[\d,]*(?:\.\d+)?|\b\d{1,2},\d{2},\d{3}\b|\b\d{2},\d{3}\b|\b\d{5,7}\b", re.I)
DURATION_RE = re.compile(
    r"\b\d+\s*d\s*/\s*\d+\s*n\b|\b(?:\d+|" + "|".join(NUM_WORDS.values()) + r"|a|one)\s*"
    r"(?:days?|nights?|weeks?|d)\b(?:\s+\d+\s*nights?)?|\blong weekend\b|\bweekend\b", re.I)
DATES_RE = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s*(?:-|to)\s*\d{1,2}(?:st|nd|rd|th)?\s+" + MONTH_RE + r"|"
    + MONTH_RE + r"\s+\d{1,2}\s*-\s*\d{1,2}|"
    r"(?:first week|1st week|last week|end|start|beginning|early|late)\s+of\s+" + MONTH_RE + r"|"
    r"(?:early|late)\s+" + MONTH_RE + r"|" + MONTH_RE + r"\s+end|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+" + MONTH_RE + r"|" + MONTH_RE + r"\s+\d{1,2}(?:st|nd|rd|th)?|"
    + MONTH_RE + r"|next month|(?:next|coming) week|(?:this|coming) weekend|"
    + "|".join(re.escape(f.lower()) for forms in FESTIVALS.values() for f in forms) + r")\b", re.I)


def rule_extract(text: str) -> list[dict]:
    """Fallback NER: gazetteers + regex. Returns entities like the dataset ({slot,text,start,end,value})."""
    found: list[dict] = []
    taken = [False] * len(text)

    def add(slot, m):
        s, e = m.span()
        if any(taken[s:e]):
            return
        for i in range(s, e):
            taken[i] = True
        found.append({"slot": slot, "text": text[s:e], "start": s, "end": e,
                      "value": normalize(slot, text[s:e])})

    for m in DATES_RE.finditer(text):
        # "may" is too often a verb: only accept it with a day number / qualifier
        if m.group(0).lower() == "may" and not re.search(
                r"\b(in|during|this|next|by|early|late|mid|of|till|until|from)\s*$", text[:m.start()].lower()):
            continue
        add("travel_dates", m)
    for m in DURATION_RE.finditer(text):
        if m.group(0).lower() in ("weekend",) and any(f["slot"] == "travel_dates" for f in found):
            continue
        add("duration", m)
    for m in BUDGET_RE.finditer(text):
        if parse_budget(m.group(0)):
            add("budget", m)
    for slot in ("accommodation_preference", "destination", "preferred_activities"):
        for m in _surface_regex(slot).finditer(text):
            add(slot, m)
    return sorted(found, key=lambda e: e["start"])


# ----------------------------------------------------------------------------- message-level slots
_GROUP_KEYS = {
    "FAMILY": [r"\bfamily\b", r"\bkids?\b", r"\bchildren\b", r"\bparents\b", r"\bin-laws\b"],
    "COUPLE": [r"\bwife\b", r"\bhusband\b", r"\bpartner\b", r"\bgirlfriend\b", r"\bboyfriend\b",
               r"\bfianc[eé]e?\b", r"\btwo of us\b", r"\bhoneymoon\b"],
    "FRIENDS": [r"\bfriends?\b", r"\bgang\b", r"\bbuddies\b", r"\bcolleagues\b"],
    "SOLO": [r"\bsolo\b", r"\balone\b", r"\bby myself\b", r"\bjust me\b", r"\bonly me\b"],
}
_MOTIVATION_KEYS = {
    "RELAXATION": [r"\brelax", r"\bunwind", r"\bpeaceful\b", r"\bchill\b", r"\bcalm\b", r"\blaid back\b"],
    "WORK_STRESS": [r"\bwork\b.*\b(stress|pressure|crazy)", r"\boffice\b", r"\bburnt? ?out\b", r"\bgrind\b"],
    "ADVENTURE": [r"\badventur", r"\bthrill", r"\badrenaline\b"],
    "CELEBRATION": [r"\banniversary\b", r"\bbirthday\b", r"\bhoneymoon\b", r"\bcelebrat"],
    "SIGHTSEEING": [r"\bsightseeing\b", r"\bexplore the (city|place)", r"\bsee the sights\b"],
    "SPIRITUAL": [r"\bpilgrimage\b", r"\bspiritual\b", r"\bdarshan\b", r"\btemples?\b"],
}


def travel_type(text: str) -> str:
    t = text.lower()
    for tt, pats in _GROUP_KEYS.items():
        if any(re.search(p, t) for p in pats):
            return tt
    return "NONE"


def travel_motivation(text: str) -> str:
    t = text.lower()
    for mot, phrases in motivations().items():
        if any(p.lower() in t for p in phrases):
            return mot
    for mot, pats in _MOTIVATION_KEYS.items():
        if any(re.search(p, t) for p in pats):
            return mot
    return "NONE"


assert set(_GROUP_KEYS) == set(GROUP_PHRASES)
