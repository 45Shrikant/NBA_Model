"""NLU: intent, sentiment, entities, travel_type, travel_motivation for one customer message.

Uses the fine-tuned models saved by train/ (models/intent, models/sentiment, models/ner) when they
exist. Any missing model is replaced by a rule-based fallback so the agent always runs; the
`sources` field of the result says which one produced each output.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from src.common import INTENTS, ROOT, word_tokens

from . import normalize as nz

MODELS = ROOT / "models"


@dataclass
class NLUResult:
    text: str
    intent: str
    intent_conf: float
    sentiment: str
    sentiment_conf: float
    entities: list[dict]
    travel_type: str
    travel_motivation: str
    sources: dict = field(default_factory=dict)

    @property
    def has_info(self) -> bool:
        return bool(self.entities) or self.travel_type != "NONE" or self.travel_motivation != "NONE"


def _dtype():
    """bfloat16 halves memory (3 roberta-base models ~0.75 GB instead of ~1.5 GB); MYYATRA_FP32=1 to disable."""
    import os
    import torch
    return torch.float32 if os.environ.get("MYYATRA_FP32") == "1" else torch.bfloat16


def _has_model(d: Path) -> bool:
    return (d / "config.json").exists()


# ----------------------------------------------------------------------------- transformer wrappers
class _SeqClassifier:
    def __init__(self, d: Path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(d)
        self.model = AutoModelForSequenceClassification.from_pretrained(d, dtype=_dtype()).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def __call__(self, text: str) -> tuple[str, float]:
        with self.torch.no_grad():
            enc = self.tok(text, truncation=True, max_length=64, return_tensors="pt")
            p = self.model(**enc).logits.float().softmax(-1)[0]
        i = int(p.argmax())
        return self.id2label[i], float(p[i])


class _TokenTagger:
    def __init__(self, d: Path):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.torch = torch
        try:
            self.tok = AutoTokenizer.from_pretrained(d, add_prefix_space=True)
        except Exception:
            self.tok = AutoTokenizer.from_pretrained(d)
        self.model = AutoModelForTokenClassification.from_pretrained(d, dtype=_dtype()).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def __call__(self, text: str) -> list[dict]:
        words = word_tokens(text)
        if not words:
            return []
        with self.torch.no_grad():
            enc = self.tok([w for w, _, _ in words], is_split_into_words=True, truncation=True,
                           max_length=128, return_tensors="pt")
            pred = self.model(**{k: v for k, v in enc.items()}).logits.argmax(-1)[0].tolist()
        tags = ["O"] * len(words)
        seen = set()
        for j, w in enumerate(enc.word_ids(0)):
            if w is not None and w not in seen:
                seen.add(w)
                tags[w] = self.id2label[pred[j]]
        # BIO -> spans (a stray I- starts a new span)
        spans, cur = [], None
        for (w, s, e), tag in zip(words, tags):
            if tag == "O":
                cur = None
                continue
            pre, slot = tag.split("-", 1)
            if pre == "I" and cur and cur["slot"] == slot:
                cur["end"] = e
            else:
                cur = {"slot": slot, "start": s, "end": e}
                spans.append(cur)
        for sp in spans:
            sp["text"] = text[sp["start"]:sp["end"]]
            sp["value"] = nz.normalize(sp["slot"], sp["text"])
        return spans


# ----------------------------------------------------------------------------- rule fallbacks
_INTENT_RULES = [
    ("HUMAN_ASSISTANCE", r"\b(human|real person|agent|executive|someone|call me|talk to|speak to|manager)\b"),
    ("PACKAGE_OBJECTION", r"\b(too (expensive|costly|much|long|short)|costly|expensive|not (interested|good|happy|"
                          r"sure about)|don'?t like|cheaper|over ?budget|out of (my )?budget|pricey|something else)\b"),
    ("BOOKING_ENQUIRY", r"\b(book|booking|confirm|go ahead|proceed|lock|reserve|quote|quotation|pay|payment|"
                        r"let'?s do it|finali[sz]e)\b"),
    ("ACCOMMODATION_ENQUIRY", r"\b(hotel|resort|stay|villa|homestay|room|accommodation|hostel|houseboat|star)\b"),
    ("BUDGET_ENQUIRY", r"\b(budget|price|cost|rupees|rs|inr|lakh|₹|afford|\d+k)\b"),
    ("ACTIVITY_ENQUIRY", r"\b(activit|things to do|adventure|trek|scuba|rafting|safari|sightseeing|water sports|"
                         r"paragliding|snorkel)"),
    ("DATE_ENQUIRY", r"\b(when|dates?|month|week|weekend|diwali|christmas|new year|holi|"
                     + nz.MONTH_RE[3:-1] + r")\b"),
    ("PACKAGE_SEARCH", r"\b(packages?|deals?|offers?|options)\b"),
    ("INFORMATION_REQUEST", r"\b(visa|weather|include[sd]?|inclusions?|meals?|flights?|transfer|refund|"
                            r"cancel|safe|documents?|what about|is it|does it)\b"),
    ("DESTINATION_SEARCH", r"\b(where|destination|suggest|recommend|place|visit|go to)\b"),
    ("TRIP_PLANNING", r"\b(trip|holiday|vacation|travel|plan|getaway|tour)\b"),
    ("GREETING", r"^\s*(hi+|hello+|hey+|namaste|good (morning|evening|afternoon)|hola)\b"),
]
_POS = r"\b(great|awesome|perfect|love|nice|good|excellent|amazing|thanks|thank you|wonderful|cool|super|yay)\b|[😊😍👍🙂❤]"
_NEG = (r"\b(bad|worst|terrible|annoy|frustrat|angry|useless|waste|expensive|costly|not happy|disappoint|"
        r"too much|ridiculous|stop|irritat|no questions)\b|[😡😠👎😤]")


def rule_intent(text: str, entities: list[dict]) -> tuple[str, float]:
    t = text.lower()
    for intent, pat in _INTENT_RULES:
        if re.search(pat, t):
            return intent, 0.5
    if entities:  # an answer that carries a slot is labelled by topic
        topic = {"budget": "BUDGET_ENQUIRY", "travel_dates": "DATE_ENQUIRY", "duration": "TRIP_PLANNING",
                 "destination": "DESTINATION_SEARCH", "preferred_activities": "ACTIVITY_ENQUIRY",
                 "accommodation_preference": "ACCOMMODATION_ENQUIRY"}
        return topic[entities[0]["slot"]], 0.4
    return "TRIP_PLANNING", 0.2


def rule_sentiment(text: str) -> tuple[str, float]:
    t = text.lower()
    if re.search(_NEG, t):
        return "NEGATIVE", 0.5
    if re.search(_POS, t):
        return "POSITIVE", 0.5
    return "NEUTRAL", 0.5


# ----------------------------------------------------------------------------- facade
class NLU:
    def __init__(self, models_dir: Path = MODELS, use_models: bool = True):
        self.intent_m = self.sent_m = self.ner_m = None
        self.load_errors: dict[str, str] = {}
        if use_models:
            for attr, sub, cls in (("intent_m", "intent", _SeqClassifier), ("sent_m", "sentiment", _SeqClassifier),
                                   ("ner_m", "ner", _TokenTagger)):
                # models/<task> or models/models/<task> (as copied from Drive)
                d = next((c for c in (models_dir / sub, models_dir / "models" / sub) if _has_model(c)), None)
                if d is None:
                    continue
                try:
                    setattr(self, attr, cls(d))
                except (OSError, RuntimeError, MemoryError) as e:  # e.g. not enough memory: fall back to rules
                    self.load_errors[sub] = f"{type(e).__name__}: {str(e)[:120]}"

    def status(self) -> dict:
        def one(m, sub):
            return "model" if m else ("rules (model failed to load)" if sub in self.load_errors else "rules")
        return {"intent": one(self.intent_m, "intent"), "sentiment": one(self.sent_m, "sentiment"),
                "ner": one(self.ner_m, "ner")}

    def __call__(self, text: str) -> NLUResult:
        ents = self.ner_m(text) if self.ner_m else nz.rule_extract(text)
        if self.intent_m:
            intent, ic = self.intent_m(text)
        else:
            intent, ic = rule_intent(text, ents)
        if intent not in INTENTS:
            intent = "TRIP_PLANNING"
        sentiment, sc = self.sent_m(text) if self.sent_m else rule_sentiment(text)
        return NLUResult(text=text, intent=intent, intent_conf=round(ic, 3), sentiment=sentiment,
                         sentiment_conf=round(sc, 3), entities=ents, travel_type=nz.travel_type(text),
                         travel_motivation=nz.travel_motivation(text), sources=self.status())
