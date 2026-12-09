"""Delexicalize real (public) utterances into templates + keyword intent fallback.

Input : data/raw/public_seeds.jsonl
Output: data/interim/mined_templates.jsonl
        {id, template, text, source, original_label, n_placeholders, kw_intent}
Intent for mined templates is assigned later: GPU zero-shot weak labels when
available (data/interim/weak_labels.jsonl), else high-precision original-label
mapping / keyword rules (kw_intent). Items with no confident label are discarded.
"""
from __future__ import annotations

import re

from .common import log, path, read_jsonl, write_jsonl

# public slot name -> our placeholder
SLOT_MAP = {
    # MultiWOZ 2.2
    "train-destination": "DESTINATION", "attraction-type": "ACTIVITY", "hotel-type": "ACCOMMODATION",
    "hotel-bookday": "DATES", "train-day": "DATES", "hotel-bookstay": "DURATION",
    # SGD
    "destination": "DESTINATION", "where_to": "DESTINATION", "location": "DESTINATION",
    "city": "DESTINATION", "destination_city": "DESTINATION", "to_location": "DESTINATION",
    "check_in_date": "DATES", "departure_date": "DATES", "leaving_date": "DATES",
    "number_of_days": "DURATION", "star_rating": "ACCOMMODATION", "category": "ACTIVITY",
    # MASSIVE
    "place_name": "DESTINATION",
}
SLOT_MAP_MASSIVE_DATE = {"date": "DATES"}
# spans that may stay as literal text without hurting the template
HARMLESS = {"number_of_adults", "number_of_rooms", "number_of_seats", "hotel-bookpeople",
            "passengers", "time", "timeofday", "number_of_beds", "group_size", "travelers"}
UNIT_RE = {"DURATION": re.compile(r"^\s*(days?|nights?)\b", re.I),
           "ACCOMMODATION": re.compile(r"^\s*(-?\s*stars?)\b", re.I)}

# High-precision mapping of original public labels to our intents
ORIG_LABEL_MAP = {
    "travel_suggestion": "DESTINATION_SEARCH", "travel_alert": "INFORMATION_REQUEST",
    "travel_notification": "INFORMATION_REQUEST", "carry_on": "INFORMATION_REQUEST",
    "plug_type": "INFORMATION_REQUEST", "international_visa": "INFORMATION_REQUEST",
    "vaccines": "INFORMATION_REQUEST", "exchange_rate": "INFORMATION_REQUEST",
    "timezone": "INFORMATION_REQUEST", "weather": "INFORMATION_REQUEST",
    "greeting": "GREETING", "general_greet": "GREETING", "book_hotel": "ACCOMMODATION_ENQUIRY",
    "recommendation_events": "ACTIVITY_ENQUIRY", "find_attraction": "ACTIVITY_ENQUIRY",
    "FindAttractions": "ACTIVITY_ENQUIRY", "find_hotel": "ACCOMMODATION_ENQUIRY",
    "SearchHotel": "ACCOMMODATION_ENQUIRY", "SearchHouse": "ACCOMMODATION_ENQUIRY",
    "ReserveHotel": "BOOKING_ENQUIRY", "book_hotel_mwoz": "BOOKING_ENQUIRY", "BookHouse": "BOOKING_ENQUIRY",
}
KEYWORD_RULES = [  # (intent, regex) in priority order
    ("HUMAN_ASSISTANCE", r"\b(talk|speak|connect) (to|with) (a |an )?(human|person|agent|someone|executive)\b|\bcall me\b"),
    ("PACKAGE_OBJECTION", r"\btoo (expensive|costly|pricey)\b|\bcan'?t afford\b|\bnot worth\b"),
    ("PACKAGE_SEARCH", r"\b(package|packages|tour deal|holiday deal|all inclusive)\b"),
    ("BOOKING_ENQUIRY", r"\b(book|reserve|reservation|confirm the booking)\b"),
    ("ACCOMMODATION_ENQUIRY", r"\b(hotel|hotels|guesthouse|guest house|resort|room|rooms|stay|homestay|accommodation)\b"),
    ("BUDGET_ENQUIRY", r"\b(how much|price|cost|cheap|cheaper|budget|afford|expensive)\b"),
    ("ACTIVITY_ENQUIRY", r"\b(things to do|attraction|attractions|activities|museum|museums|park|sightseeing|events?)\b"),
    ("DATE_ENQUIRY", r"\b(best time|when should|which month|what dates?)\b"),
    ("DESTINATION_SEARCH", r"\b(where should|places? to (visit|go)|suggest a (place|destination)|recommend a (place|destination))\b"),
    ("INFORMATION_REQUEST", r"\b(visa|plug|vaccin\w*|exchange rate|weather|carry on|luggage|time zone|currency)\b"),
    ("GREETING", r"^\s*(hi|hello|hey|good (morning|evening|afternoon))\b[\s!.,]*$"),
]
_KW = [(i, re.compile(p, re.I)) for i, p in KEYWORD_RULES]


def keyword_intent(text: str, original_label: str | None = None, source: str = "") -> str | None:
    # Dialogue-level active intents (MultiWOZ/SGD) persist across turns, so they are too coarse
    # to map per utterance; only single-utterance datasets use the original-label map.
    if source in ("clinc150", "massive") and original_label in ORIG_LABEL_MAP:
        return ORIG_LABEL_MAP[original_label]
    for intent, rx in _KW:
        if rx.search(text):
            return intent
    return None


def delexicalize(text: str, spans: list[dict], source: str) -> str | None:
    """Replace mapped spans with placeholders. Returns None if the utterance is unusable."""
    smap = dict(SLOT_MAP)
    if source == "massive":
        smap.update(SLOT_MAP_MASSIVE_DATE)
    spans = sorted({(s["start"], s["end"], s["slot"]) for s in spans})
    out, pos, used = [], 0, set()
    for a, b, slot in spans:
        if a < pos:  # overlapping spans
            return None
        if slot in HARMLESS:
            continue
        ph = smap.get(slot)
        if ph is None:
            return None  # unmapped named span (hotel names, origins...) -> drop template
        if ph in used:
            return None  # keep at most one placeholder of each type
        val = text[a:b]
        if ph in UNIT_RE:
            m = UNIT_RE[ph].match(text[b:])
            if val.strip().isdigit() or val.strip().lower() in ("one", "two", "three", "four", "five"):
                if not m:
                    return None
                b += m.end()
        out.append(text[pos:a])
        out.append("{" + ph + "}")
        used.add(ph)
        pos = b
    out.append(text[pos:])
    t = re.sub(r"\s+", " ", "".join(out)).strip()
    return t


def build(cfg) -> int:
    seeds = read_jsonl(path(cfg, "raw", "public_seeds.jsonl"))
    pc = cfg["public_seeds"]
    out, seen = [], set()
    for r in seeds:
        if r["source"] == "tweet_eval":
            continue  # style / verification only
        t = delexicalize(r["text"], r.get("original_slots", []), r["source"])
        if not t:
            continue
        n_ph = len(re.findall(r"\{[A-Z]+\}", t))
        n_tok = len(t.split())
        if n_ph > pc["template_max_placeholders"] or not (pc["template_min_tokens"] <= n_tok <= pc["template_max_tokens"]):
            continue
        k = t.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append({"id": r["id"], "template": t, "text": r["text"], "source": r["source"],
                    "original_label": r["original_label"], "n_placeholders": n_ph,
                    "kw_intent": keyword_intent(r["text"], r["original_label"], r["source"])})
    n = write_jsonl(path(cfg, "interim", "mined_templates.jsonl"), out)
    log(f"[mine] {n} templates mined from {len(seeds)} seeds "
        f"({sum(1 for o in out if o['n_placeholders'])} with placeholders, "
        f"{sum(1 for o in out if o['kw_intent'])} with keyword/mapped intent)")
    return n
