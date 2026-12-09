"""Single source of truth: label lists, schema, small helpers."""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Iterable

import yaml

ROOT = Path(__file__).resolve().parent.parent

INTENTS = [
    "GREETING", "TRIP_PLANNING", "DESTINATION_SEARCH", "PACKAGE_SEARCH",
    "BUDGET_ENQUIRY", "DATE_ENQUIRY", "ACTIVITY_ENQUIRY", "ACCOMMODATION_ENQUIRY",
    "BOOKING_ENQUIRY", "PACKAGE_OBJECTION", "INFORMATION_REQUEST", "HUMAN_ASSISTANCE",
]
SENTIMENTS = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
NBA_ACTIONS = [
    "OPEN_DISCOVERY", "EXPLORE_MOTIVATION", "EXPLORE_ACTIVITIES", "ASK_BUDGET",
    "ASK_TRAVEL_DATES", "ASK_DESTINATION_STYLE", "EXPLORE_BONDING_ACTIVITIES",
    "RECOMMEND_PACKAGE", "SHOW_ALTERNATIVE", "SEND_QUOTATION", "HUMAN_HANDOFF",
]
STAGES = ["DISCOVERY", "QUALIFICATION", "RECOMMENDATION", "OBJECTION_HANDLING", "CONVERSION"]
SPAN_SLOTS = ["destination", "budget", "travel_dates", "duration",
              "preferred_activities", "accommodation_preference"]
TRAVEL_TYPES = ["SOLO", "FAMILY", "FRIENDS", "COUPLE", "NONE"]
MOTIVATIONS = ["RELAXATION", "WORK_STRESS", "ADVENTURE", "CELEBRATION",
               "SIGHTSEEING", "SPIRITUAL", "NONE"]
MISSING_VOCAB = ["DESTINATION", "BUDGET", "DATES", "DURATION", "ACTIVITIES", "ACCOMMODATION"]
SOURCES = ["template", "public_seed", "paraphrase"]

UNKNOWN = "UNKNOWN"
NONE = "NONE"

SLOT_TO_MISSING = {
    "destination": "DESTINATION", "budget": "BUDGET", "travel_dates": "DATES",
    "duration": "DURATION", "preferred_activities": "ACTIVITIES",
    "accommodation_preference": "ACCOMMODATION",
}
# Core slots used for stage computation (see docs/decisions.md)
CORE_SLOTS = ["destination", "budget", "travel_dates", "duration", "preferred_activities"]

# Template placeholders -> span slot
PLACEHOLDER_TO_SLOT = {
    "DESTINATION": "destination", "BUDGET": "budget", "DATES": "travel_dates",
    "DURATION": "duration", "ACTIVITY": "preferred_activities",
    "ACCOMMODATION": "accommodation_preference",
}
SLOT_TO_PLACEHOLDER = {v: k for k, v in PLACEHOLDER_TO_SLOT.items()}
# Non-span placeholders (message-level classification slots)
NONSPAN_PLACEHOLDERS = ["GROUP", "MOTIVATION", "STYLE"]
PLACEHOLDER_RE = re.compile(r"\{([A-Z]+)\}")

# Ask actions -> slots they try to fill
ASK_ACTION_SLOTS = {
    "ASK_BUDGET": ["budget"],
    "ASK_TRAVEL_DATES": ["travel_dates", "duration"],
    "ASK_DESTINATION_STYLE": ["destination"],
    "EXPLORE_ACTIVITIES": ["preferred_activities"],
    "EXPLORE_BONDING_ACTIVITIES": ["preferred_activities"],
    "EXPLORE_MOTIVATION": ["travel_motivation"],
}
ASK_ACTIONS = list(ASK_ACTION_SLOTS)
TERMINAL_ACTIONS = ["SEND_QUOTATION", "HUMAN_HANDOFF"]

MASTER_FIELDS = [
    "conv_id", "turn", "speaker", "text", "intent", "sentiment", "entities",
    "travel_type", "travel_motivation", "state_after", "missing_information",
    "conversation_stage", "previous_action", "next_best_action", "acceptable_actions",
    "package_shown", "source", "qa_flags",
]
NBA_CSV_COLUMNS = [
    "customer_message", "intent", "sentiment", "travel_motivation", "travel_type",
    "destination", "budget", "travel_dates", "duration", "preferred_activities",
    "accommodation_preference", "missing_information", "conversation_stage",
    "previous_action", "next_best_action",
]
NBA_CSV_EXTRA = ["acceptable_actions", "conv_id", "turn"]


def load_config(path: str | os.PathLike | None = None, small: bool = False) -> dict:
    p = Path(path) if path else ROOT / "config.yaml"
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if small:
        sm = cfg.get("small", {})
        cfg["simulation"]["n_conversations"] = sm.get("n_conversations", 40)
        cfg["simulation"]["min_per_intent"] = sm.get("min_per_intent", 20)
        cfg["simulation"]["single_pool_extra_per_intent"] = sm.get("single_pool_extra_per_intent", 5)
        cfg["report"]["review_sample_size"] = sm.get("review_sample_size", 40)
        cfg["public_seeds"]["max_per_source"] = sm.get("max_per_source", 200)
    cfg["_small"] = small
    return cfg


def path(cfg: dict, key: str, *parts: str) -> Path:
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p.joinpath(*parts) if parts else p


def rng_for(seed: int, *salt) -> random.Random:
    """Deterministic RNG derived from the global seed and a salt."""
    s = str(seed) + "|" + "|".join(map(str, salt))
    h = 0
    for ch in s:
        h = (h * 1000003 + ord(ch)) % (2 ** 61 - 1)
    return random.Random(h)


def read_jsonl(p) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(p, rows: Iterable[dict]) -> int:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def norm_text(t: str) -> str:
    """Lowercased, whitespace-normalised form used for duplicate checks."""
    return re.sub(r"\s+", " ", t.lower()).strip()


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def word_tokens(text: str) -> list[tuple[str, int, int]]:
    """Word-level pre-tokenisation (compatible with HF `is_split_into_words`)."""
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def empty_state() -> dict:
    return {
        "destination": UNKNOWN, "budget": UNKNOWN, "travel_dates": UNKNOWN,
        "duration": UNKNOWN, "preferred_activities": UNKNOWN,
        "accommodation_preference": UNKNOWN, "travel_type": UNKNOWN,
        "travel_motivation": UNKNOWN,
    }


def log(msg: str) -> None:
    print(msg[:500], flush=True)
