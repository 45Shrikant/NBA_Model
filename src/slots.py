"""Slot value samplers and surface-form generators.

Each slot has:
  sample_value(slot, rng)        -> normalized value
  render(slot, value, rng)       -> surface text whose normalized value is `value`
  sample(slot, rng)              -> (surface_text, normalized_value)

Templates are rendered into *segments*: a list of [text, slot_or_None, value]. Noise
operates on segments and offsets are rebuilt from them, so entity offsets are exact.
"""
from __future__ import annotations

import random
import re
from functools import lru_cache

import yaml

from .common import (NONSPAN_PLACEHOLDERS, PLACEHOLDER_RE, PLACEHOLDER_TO_SLOT, ROOT,
                     UNKNOWN)

GAZ = ROOT / "resources" / "gazetteers"

NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
             8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 14: "fourteen",
             15: "fifteen"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
MON_ABBR = {m: m[:3].lower() for m in MONTHS}
MON_ABBR["September"] = "sept"
FESTIVALS = {"Diwali": ["Diwali", "diwali", "Diwali holidays"],
             "Christmas": ["Christmas", "christmas", "xmas"],
             "New Year": ["New Year", "new year", "new years eve", "NYE"],
             "Holi": ["Holi", "holi"],
             "Dussehra": ["Dussehra", "dussehra", "Puja holidays", "durga puja"],
             "Summer vacation": ["summer vacation", "summer holidays", "kids summer break"],
             "Winter break": ["winter break", "winter holidays"],
             "Eid": ["Eid", "eid holidays"],
             "Independence Day weekend": ["Independence Day weekend", "15th august long weekend"]}
STYLES = {
    "BEACH": ["a beach destination", "somewhere with beaches", "a beach place", "beachy place"],
    "HILLS": ["a hill station", "hills", "somewhere in the hills", "hill station"],
    "MOUNTAINS": ["the mountains", "mountains", "somewhere in the mountains", "high altitude place"],
    "SNOW": ["somewhere with snow", "snowy place", "a snow destination"],
    "HERITAGE": ["a heritage place", "historical places", "a place with forts and history"],
    "SPIRITUAL": ["a pilgrimage place", "a spiritual destination", "temple town"],
    "WILDLIFE": ["a wildlife sanctuary", "a national park", "jungle destination"],
    "BACKWATERS": ["backwaters", "a backwater destination"],
    "CITY": ["a city break", "a big city", "an international city"],
    "DESERT": ["the desert", "a desert destination"],
    "ISLAND": ["an island", "island getaway", "a tropical island"],
}
GROUP_PHRASES = {
    "FAMILY": ["family of {n}", "with my family", "me, my wife and {k} kids", "with my parents and kids",
               "{n} of us, a family", "with family", "my family ({n} people)", "with my in-laws and kids",
               "with my wife, kids and parents", "a family trip for {n}"],
    "COUPLE": ["with my wife", "with my husband", "me and my partner", "my girlfriend and I",
               "just the two of us", "me and my fiance", "with my boyfriend", "my wife and me"],
    "FRIENDS": ["me and {f} friends", "a group of {n} friends", "with my college friends", "with the gang",
                "{n} of us, all friends", "with my office friends", "bunch of friends", "a friends trip, {n} people"],
    "SOLO": ["just me", "solo", "alone", "by myself", "a solo trip", "only me"],
}


# ----------------------------------------------------------------------------- gazetteers
@lru_cache(maxsize=None)
def destinations() -> list[dict]:
    out = []
    for line in (GAZ / "destinations.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        canon, style, *rest = [p.strip() for p in line.split("|")]
        aliases = [a.strip() for a in rest[0].split(",")] if rest and rest[0] else []
        out.append({"canonical": canon, "style": style, "aliases": aliases or [canon.lower()]})
    return out


def _variant_file(name: str) -> dict[str, list[str]]:
    out = {}
    for line in (GAZ / name).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        canon, variants = [p.strip() for p in line.split("|", 1)]
        out[canon] = [v.strip() for v in variants.split(",") if v.strip()]
    return out


@lru_cache(maxsize=None)
def activities() -> dict[str, list[str]]:
    return _variant_file("activities.txt")


@lru_cache(maxsize=None)
def accommodations() -> dict[str, list[str]]:
    return _variant_file("accommodations.txt")


@lru_cache(maxsize=None)
def motivations() -> dict[str, list[str]]:
    with open(GAZ / "motivations.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def dest_index() -> dict[str, dict]:
    return {d["canonical"]: d for d in destinations()}


# ----------------------------------------------------------------------------- budget
def _fmt_indian(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def _k(n: int) -> str:
    return f"{n // 1000}k" if n % 1000 == 0 else str(n)


def _lakh(n: int) -> str:
    v = n / 100000
    return (f"{v:.1f}" if v % 1 else f"{int(v)}")


def sample_budget(rng: random.Random) -> int:
    band = rng.random()
    if band < 0.45:
        return rng.choice(range(15, 80, 5)) * 1000
    if band < 0.8:
        return rng.choice(range(80, 200, 10)) * 1000
    return rng.choice([200, 250, 300, 350, 400, 500]) * 1000


def render_budget(v: int, rng: random.Random, bare: bool = False) -> str:
    if bare:  # template already has a qualifier ("under {BUDGET}")
        forms = [str(v), _fmt_indian(v), "₹" + _fmt_indian(v), "Rs " + _k(v), _k(v), _k(v)]
        if v >= 100000 and v % 50000 == 0:
            forms += [f"{_lakh(v)} lakh", f"{_lakh(v)}L"]
        return rng.choice(forms)
    forms = [str(v), _fmt_indian(v), "₹" + _fmt_indian(v), "Rs " + _k(v), "Rs. " + _fmt_indian(v),
             "INR " + str(v), _k(v), _k(v), f"under {_k(v)}", f"max {_k(v)}", f"around {_k(v)}",
             f"within {_k(v)}", f"{_k(v)} total", f"{_k(v)} per person"]
    if v < 100000 and v % 1000 == 0:
        forms += [f"around {v // 1000} thousand", f"{v // 1000} thousand"]
        if v >= 20000:
            forms.append(f"{_k(v - 10000).rstrip('k')}-{_k(v)}")
    if v >= 100000 and v % 50000 == 0:
        forms += [f"{_lakh(v)} lakh", f"{_lakh(v)} lakhs", f"{_lakh(v)}L", f"around {_lakh(v)} lakh",
                  f"under {_lakh(v)} lakh"]
    return rng.choice(forms)


# ----------------------------------------------------------------------------- duration
def sample_duration(rng: random.Random) -> int:
    return rng.choices([2, 3, 4, 5, 6, 7, 8, 10, 12, 14], [6, 10, 12, 14, 9, 10, 4, 5, 2, 2])[0]


def render_duration(d: int, rng: random.Random) -> str:
    forms = [f"{d} days", f"{d} days", f"{d}D/{d - 1}N", f"{d}d"]
    if d > 2:
        forms += [f"{d} days {d - 1} nights", f"{d - 1} nights"]
    if d in NUM_WORDS:
        forms.append(f"{NUM_WORDS[d]} days")
    if d - 1 in NUM_WORDS and d > 2:
        forms.append(f"{NUM_WORDS[d - 1]} nights")
    if d == 7:
        forms += ["a week", "one week", "1 week"]
    if d == 2:
        forms += ["weekend", "a weekend", "2 days"]
    if d == 3:
        forms += ["long weekend", "a long weekend"]
    if d == 14:
        forms += ["two weeks", "2 weeks"]
    if d == 10:
        forms += ["10 days", "ten days"]
    return rng.choice(forms)


# ----------------------------------------------------------------------------- dates
def sample_dates(rng: random.Random) -> str:
    kind = rng.choices(["month", "next", "day", "end", "start", "fest", "range"],
                       [30, 6, 12, 10, 10, 14, 12])[0]
    m = rng.choice(MONTHS)
    if kind == "month":
        return m
    if kind == "next":
        return rng.choice(["NEXT_MONTH", "NEXT_WEEK", "THIS_WEEKEND"])
    if kind == "day":
        return f"{m} {rng.randint(1, 28)}"
    if kind == "end":
        return f"{m} (late)"
    if kind == "start":
        return f"{m} (early)"
    if kind == "fest":
        return rng.choice(list(FESTIVALS))
    d1 = rng.randint(1, 20)
    return f"{m} {d1}-{d1 + rng.randint(3, 7)}"


def _ord(n: int) -> str:
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def render_dates(v: str, rng: random.Random) -> str:
    if v in FESTIVALS:
        return rng.choice(FESTIVALS[v])
    if v == "NEXT_MONTH":
        return rng.choice(["next month", "sometime next month", "next month itself"])
    if v == "NEXT_WEEK":
        return rng.choice(["next week", "coming week"])
    if v == "THIS_WEEKEND":
        return rng.choice(["this weekend", "coming weekend"])
    parts = v.split(" ", 1)
    m = parts[0]
    ab = MON_ABBR[m]
    if len(parts) == 1:
        return rng.choice([m, m, m.lower(), ab, f"{m} month"])
    rest = parts[1]
    if rest == "(late)":
        return rng.choice([f"{ab} end", f"end of {m}", f"late {m}", f"last week of {m}", f"{m.lower()} end"])
    if rest == "(early)":
        return rng.choice([f"first week of {m}", f"early {m}", f"start of {m}", f"1st week of {ab}",
                           f"beginning of {m.lower()}"])
    if "-" in rest:
        a, b = rest.split("-")
        return rng.choice([f"{a}-{b} {ab.capitalize()}", f"{_ord(int(a))} to {_ord(int(b))} {m}",
                           f"{ab} {a}-{b}", f"{a} to {b} {m.lower()}"])
    d = int(rest)
    return rng.choice([f"{_ord(d)} {m}", f"{m} {d}", f"{d} {ab}", f"{_ord(d)} {ab}", f"{d} {m.lower()}"])


# ----------------------------------------------------------------------------- destination / style
def sample_destination(rng: random.Random) -> str:
    ds = destinations()
    # Indian destinations dominate; international ones are the tail of the file
    return rng.choice(ds)["canonical"]


def render_destination(v: str, rng: random.Random) -> str:
    if v.startswith("STYLE:"):
        return rng.choice(STYLES[v.split(":", 1)[1]])
    d = dest_index().get(v)
    if not d:
        return v
    return rng.choice([d["canonical"], d["canonical"]] + d["aliases"])


def sample_style(rng: random.Random) -> str:
    return "STYLE:" + rng.choice(list(STYLES))


# ----------------------------------------------------------------------------- activities / accommodation
def sample_activity(rng: random.Random) -> str:
    return rng.choice(list(activities()))


def render_activity(v: str, rng: random.Random) -> str:
    return rng.choice(activities().get(v, [v]))


def sample_accommodation(rng: random.Random) -> str:
    return rng.choice(list(accommodations()))


def render_accommodation(v: str, rng: random.Random) -> str:
    return rng.choice(accommodations().get(v, [v]))


SAMPLERS = {
    "destination": sample_destination, "budget": sample_budget, "travel_dates": sample_dates,
    "duration": sample_duration, "preferred_activities": sample_activity,
    "accommodation_preference": sample_accommodation,
}
RENDERERS = {
    "destination": render_destination, "budget": render_budget, "travel_dates": render_dates,
    "duration": render_duration, "preferred_activities": render_activity,
    "accommodation_preference": render_accommodation,
}


def sample_value(slot: str, rng: random.Random):
    return SAMPLERS[slot](rng)


def render(slot: str, value, rng: random.Random) -> str:
    return RENDERERS[slot](value, rng)


def sample(slot: str, rng: random.Random):
    v = sample_value(slot, rng)
    return render(slot, v, rng), v


# ----------------------------------------------------------------------------- group / motivation
def render_group(travel_type: str, rng: random.Random) -> str:
    t = rng.choice(GROUP_PHRASES[travel_type])
    return t.format(n=rng.randint(3, 8), k=rng.choice(["two", "2", "three", "one"]), f=rng.randint(2, 6))


def render_motivation(mot: str, rng: random.Random) -> str:
    return rng.choice(motivations()[mot])


# ----------------------------------------------------------------------------- templates -> segments
def placeholders(template: str) -> list[str]:
    return PLACEHOLDER_RE.findall(template)


QUALIFIER_RE = re.compile(r"\b(under|around|within|max|up to|upto|below|about|than|approx|roughly|limit)\s*$", re.I)
DATE_PREP_RE = re.compile(r"\b(in|on|for|during|around|by|before|from|till|until|after|of|between|is|are|"
                          r"maybe|probably|thinking|planning|sometime|be|was|over)\s*$", re.I)


def date_prefix(value: str, preceding: str) -> str:
    """Preposition to insert before a date surface when the template has none."""
    if DATE_PREP_RE.search(preceding) or value in ("NEXT_MONTH", "NEXT_WEEK", "THIS_WEEKEND"):
        return ""
    if value in FESTIVALS:
        return "during " if preceding.strip() else "around "
    if re.match(r"^[A-Z][a-z]+ \d+$", value):
        return "on "
    return "in "


def render_template(template: str, values: dict, rng: random.Random):
    """Render a template into segments.

    values: optional {slot: normalized value, 'travel_type': X, 'travel_motivation': Y,
                      'style': 'STYLE:BEACH'}; missing values are sampled.
    Returns (segments, meta) where meta has travel_type / travel_motivation (NONE if absent).
    """
    segs: list[list] = []
    meta = {"travel_type": "NONE", "travel_motivation": "NONE"}
    pos = 0
    for m in PLACEHOLDER_RE.finditer(template):
        if m.start() > pos:
            segs.append([template[pos:m.start()], None, None])
        ph = m.group(1)
        if ph == "STYLE":
            v = values.get("style") or sample_style(rng)
            segs.append([render_destination(v, rng), "destination", v])
        elif ph in PLACEHOLDER_TO_SLOT:
            slot = PLACEHOLDER_TO_SLOT[ph]
            v = values.get(slot)
            occ = sum(1 for x in segs if x[1] == slot)
            if isinstance(v, list):  # e.g. several activities: use them in order
                v = v[occ] if occ < len(v) else None
            elif occ and slot == "preferred_activities":
                v = None  # second {ACTIVITY} gets a fresh value
            if v in (None, UNKNOWN):
                v = sample_value(slot, rng)
            before = "".join(x[0] for x in segs)
            if slot == "budget":
                surf = render_budget(v, rng, bare=bool(QUALIFIER_RE.search(before)))
            else:
                surf = render(slot, v, rng)
            if slot == "travel_dates":
                pre = date_prefix(v, before)
                if pre and surf.split(" ")[0].lower() in ("during", "end", "late", "early", "first",
                                                          "start", "beginning", "last", "1st"):
                    pre = ""
                if pre:
                    segs.append([pre, None, None])
            segs.append([surf, slot, v])
        elif ph == "GROUP":
            tt = values.get("travel_type")
            if tt in (None, UNKNOWN, "NONE"):
                tt = rng.choice(["FAMILY", "COUPLE", "FRIENDS", "SOLO"])
            meta["travel_type"] = tt
            segs.append([render_group(tt, rng), None, None])
        elif ph == "MOTIVATION":
            mv = values.get("travel_motivation")
            if mv in (None, UNKNOWN, "NONE"):
                mv = rng.choice([k for k in motivations()])
            meta["travel_motivation"] = mv
            segs.append([render_motivation(mv, rng), None, None])
        else:
            segs.append([m.group(0), None, None])
        pos = m.end()
    if pos < len(template):
        segs.append([template[pos:], None, None])
    return segs, meta


def segments_to_text(segs) -> tuple[str, list[dict]]:
    text, ents, pos = [], [], 0
    for s, slot, v in segs:
        if slot:
            ents.append({"slot": slot, "text": s, "start": pos, "end": pos + len(s), "value": v})
        text.append(s)
        pos += len(s)
    return "".join(text), ents


assert all(p not in PLACEHOLDER_TO_SLOT for p in NONSPAN_PLACEHOLDERS)
