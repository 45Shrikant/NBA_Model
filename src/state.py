"""Session state tracker: slot memory, missing info, stage, action bookkeeping."""
from __future__ import annotations

from collections import Counter

from .common import (ASK_ACTION_SLOTS, CORE_SLOTS, SLOT_TO_MISSING, SPAN_SLOTS, UNKNOWN,
                     empty_state)

EMPTY = (None, "", UNKNOWN, "NONE")


def merge_activities(old, new) -> str:
    items = set() if old in EMPTY else set(old.split("; "))
    items |= set(new) if isinstance(new, (list, tuple, set)) else {new}
    return "; ".join(sorted(items))


def extractions_from_message(entities: list[dict], travel_type: str, motivation: str) -> dict:
    """Entities (with normalized `value`) + message-level slots -> {slot: value}."""
    ex: dict = {}
    for e in entities:
        if e["slot"] == "preferred_activities":
            ex.setdefault("preferred_activities", []).append(e["value"])
        else:
            ex[e["slot"]] = e["value"]
    if travel_type not in EMPTY:
        ex["travel_type"] = travel_type
    if motivation not in EMPTY:
        ex["travel_motivation"] = motivation
    return ex


class SessionState:
    def __init__(self):
        self.slots = empty_state()
        self.previous_action = "NONE"
        self.package_shown = False
        self.alternatives_shown = 0
        self.ask_counts: Counter = Counter()
        self.objections = 0
        self.neg_streak = 0
        self.turn = 0
        self.quotation_requested = False
        self.last_intent = None
        self.last_sentiment = None
        self.changed_slots: list[str] = []

    # ------------------------------------------------------------------ memory
    def merge(self, extractions: dict) -> list[str]:
        """Merge one message's extractions. Empty values never overwrite known values;
        new explicit values override old ones; activities accumulate."""
        changed = []
        for slot, val in extractions.items():
            if val in EMPTY or (isinstance(val, list) and not val):
                continue
            if slot == "preferred_activities":
                new = merge_activities(self.slots[slot], val)
            else:
                new = val
            if self.slots.get(slot) != new:
                changed.append(slot)
            self.slots[slot] = new
        self.changed_slots = changed
        return changed

    def known(self, slot: str) -> bool:
        return self.slots.get(slot) not in EMPTY

    def missing_information(self) -> list[str]:
        return [SLOT_TO_MISSING[s] for s in SPAN_SLOTS if not self.known(s)]

    def core_known(self) -> int:
        return sum(self.known(s) for s in CORE_SLOTS)

    def qualified(self) -> bool:
        return (self.known("budget") and self.known("travel_dates") and self.known("duration")
                and (self.known("destination") or self.known("preferred_activities")))

    # ------------------------------------------------------------------ turn bookkeeping
    def observe(self, intent: str, sentiment: str) -> None:
        """Record a customer turn (call after merge, before stage / NBA)."""
        self.turn += 1
        self.neg_streak = self.neg_streak + 1 if sentiment == "NEGATIVE" else 0
        if intent == "PACKAGE_OBJECTION":
            self.objections += 1
        if intent == "BOOKING_ENQUIRY" and self.package_shown:
            self.quotation_requested = True
        self.last_intent, self.last_sentiment = intent, sentiment

    def conversation_stage(self) -> str:
        it, se = self.last_intent, self.last_sentiment
        if it == "PACKAGE_OBJECTION" or (se == "NEGATIVE" and self.package_shown and
                                         self.previous_action in ("RECOMMEND_PACKAGE", "SHOW_ALTERNATIVE")):
            return "OBJECTION_HANDLING"
        if (it == "BOOKING_ENQUIRY" and self.package_shown) or self.quotation_requested:
            return "CONVERSION"
        if self.qualified() or self.package_shown:
            return "RECOMMENDATION"
        if self.core_known() >= 2:
            return "QUALIFICATION"
        return "DISCOVERY"

    def ask_slot_filled(self, action: str) -> bool:
        """True if every slot this ask action targets is already known."""
        slots = ASK_ACTION_SLOTS.get(action)
        return bool(slots) and all(self.known(s) for s in slots)

    def apply_action(self, action: str) -> None:
        self.previous_action = action
        if action in ASK_ACTION_SLOTS:
            self.ask_counts[action] += 1
        if action == "RECOMMEND_PACKAGE":
            self.package_shown = True
        if action == "SHOW_ALTERNATIVE":
            self.package_shown = True
            self.alternatives_shown += 1

    def snapshot(self) -> dict:
        return dict(self.slots)
