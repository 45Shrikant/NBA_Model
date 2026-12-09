"""Template banks (hand-written, mined, paraphrased) and message generation."""
from __future__ import annotations

import random
import re
from functools import lru_cache

import yaml

from .common import INTENTS, PLACEHOLDER_RE, ROOT, SENTIMENTS
from .noise import apply_noise
from .slots import render_template, segments_to_text

TPL = ROOT / "resources" / "templates"
SENT_TAG = {"##POS": "POSITIVE", "##NEG": "NEGATIVE", "##NEU": "NEUTRAL"}
POS_RE = re.compile(r"\b(thanks?|thank you|thx|great|awesome|love|lovely|perfect|excited|amazing|wonderful|"
                    r"happy|fantastic)\b|😊|😍|👍|✨", re.I)
NEG_RE = re.compile(r"\b(too expensive|not happy|annoying|ridiculous|waste|frustrat\w*|useless|"
                    r"disappointed|terrible|worst|ugh)\b|😤|😒|🙄|😕", re.I)


def _split_tag(s: str):
    s = s.strip()
    for tag, lab in SENT_TAG.items():
        if s.endswith(tag):
            return s[: -len(tag)].strip(), lab
    return s, None


@lru_cache(maxsize=None)
def intent_bank() -> dict:
    with open(TPL / "intents.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    bank = {}
    for intent, spec in raw.items():
        assert intent in INTENTS, intent
        default = spec["sentiment"]
        bank[intent] = []
        for i, t in enumerate(spec["templates"]):
            text, sent = _split_tag(t)
            bank[intent].append({"id": f"hw-{intent}-{i:03d}", "template": text,
                                 "sentiment": sent or default, "source": "template"})
    return bank


def default_sentiment(intent: str) -> str:
    with open(TPL / "intents.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)[intent]["sentiment"]


@lru_cache(maxsize=None)
def _defaults() -> dict:
    with open(TPL / "intents.yaml", encoding="utf-8") as f:
        return {k: v["sentiment"] for k, v in yaml.safe_load(f).items()}


def _parse_entry(e: str, key: str) -> dict:
    intent, rest = [p.strip() for p in e.split("::", 1)]
    assert intent in INTENTS, (intent, e)
    text, sent = _split_tag(rest)
    return {"intent": intent, "template": text, "sentiment": sent or _defaults()[intent],
            "source": "template", "id": key}


@lru_cache(maxsize=None)
def reply_bank() -> dict:
    with open(TPL / "replies_to_actions.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {a: {c: [_parse_entry(e, f"rp-{a}-{c}-{i:02d}") for i, e in enumerate(lst)]
                for c, lst in cats.items()} for a, cats in raw.items()}


@lru_cache(maxsize=None)
def opener_bank() -> dict:
    with open(TPL / "openers.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {c: [_parse_entry(e, f"op-{c}-{i:02d}") for i, e in enumerate(lst)] for c, lst in raw.items()}


@lru_cache(maxsize=None)
def objection_bank() -> dict:
    with open(TPL / "objections.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {c: [_parse_entry(e, f"ob-{c}-{i:02d}") for i, e in enumerate(lst)] for c, lst in raw.items()}


def all_handwritten() -> list[dict]:
    """Every hand-written template with intent/sentiment and its pool key (for paraphrasing)."""
    out = []
    for intent, lst in intent_bank().items():
        out += [{**t, "intent": intent, "pool": f"intent:{intent}"} for t in lst]
    for a, cats in reply_bank().items():
        for c, lst in cats.items():
            out += [{**t, "pool": f"reply:{a}:{c}"} for t in lst]
    for c, lst in opener_bank().items():
        out += [{**t, "pool": f"opener:{c}"} for t in lst]
    for c, lst in objection_bank().items():
        out += [{**t, "pool": f"objection:{c}"} for t in lst]
    return out


def final_sentiment(intent: str, base: str, text: str) -> str:
    """Template sentiment adjusted by deterministic rules (objections/complaints -> NEGATIVE,
    thanks/excitement -> POSITIVE)."""
    if intent == "PACKAGE_OBJECTION" or NEG_RE.search(text):
        return "NEGATIVE"
    if base == "NEUTRAL" and POS_RE.search(text):
        return "POSITIVE"
    assert base in SENTIMENTS
    return base


def generate(entry: dict, values: dict, rng: random.Random, noise_cfg: dict | None) -> dict:
    """Render one template entry into a labelled message (text, entities, labels, noise ops)."""
    segs, meta = render_template(entry["template"], values, rng)
    base = entry["sentiment"]
    ops = []
    if noise_cfg:
        segs, ops = apply_noise(segs, noise_cfg, rng, entry["intent"], base)
    text, ents = segments_to_text(segs)
    if not text.strip():
        text, ents = segments_to_text(render_template(entry["template"], values, rng)[0])
    flags = ["typo_in_entity"] if "typo_in_entity" in ops else []
    return {"text": text, "intent": entry["intent"],
            "sentiment": final_sentiment(entry["intent"], base, text), "entities": ents,
            "travel_type": meta["travel_type"], "travel_motivation": meta["travel_motivation"],
            "source": entry.get("source", "template"), "template_id": entry.get("id"),
            "noise": ops, "qa_flags": flags}


def placeholder_set(t: str) -> list[str]:
    return sorted(PLACEHOLDER_RE.findall(t))
