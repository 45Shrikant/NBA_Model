"""Playbook NBA labeler.

acceptable(state, msg) is deterministic and returns (acceptable_actions, rule_id, default_label).
choose(...) picks the label: the rule's default, or for ask turns a sample from the valid asks
weighted by the conversation's sales style. Optional Gemini hook for multi-option turns.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import urllib.request

from .common import ASK_ACTIONS, ROOT
from .state import SessionState

GROUP_TYPES = ("FAMILY", "FRIENDS", "COUPLE")
POST_PACKAGE_INTENTS = {"INFORMATION_REQUEST", "ACTIVITY_ENQUIRY", "ACCOMMODATION_ENQUIRY",
                        "PACKAGE_SEARCH", "DESTINATION_SEARCH", "DATE_ENQUIRY", "BUDGET_ENQUIRY",
                        "TRIP_PLANNING", "GREETING"}


def valid_asks(st: SessionState, cfg: dict) -> list[str]:
    sim = cfg["simulation"]
    cap = sim["max_asks_per_action"]
    ok = lambda a: st.ask_counts[a] < cap  # noqa: E731
    k = st.known
    asks = []
    if not k("travel_motivation") and st.core_known() < sim["early_core_threshold"] and ok("EXPLORE_MOTIVATION"):
        asks.append("EXPLORE_MOTIVATION")
    if not k("budget") and ok("ASK_BUDGET"):
        asks.append("ASK_BUDGET")
    if (not k("travel_dates") or not k("duration")) and ok("ASK_TRAVEL_DATES"):
        asks.append("ASK_TRAVEL_DATES")
    if not k("destination") and not k("preferred_activities") and ok("ASK_DESTINATION_STYLE"):
        asks.append("ASK_DESTINATION_STYLE")
    if not k("preferred_activities") and ok("EXPLORE_ACTIVITIES"):
        asks.append("EXPLORE_ACTIVITIES")
    core4 = sum(k(s) for s in ("destination", "budget", "travel_dates", "duration"))
    if (st.slots["travel_type"] in GROUP_TYPES and not k("preferred_activities") and core4 >= 2
            and ok("EXPLORE_BONDING_ACTIVITIES")):
        asks.append("EXPLORE_BONDING_ACTIVITIES")
    return asks


def acceptable(st: SessionState, msg: dict, cfg: dict) -> tuple[list[str], str, str | None]:
    """msg: {intent, sentiment, has_info (bool)}. State must already be merged + observed."""
    it = msg["intent"]
    # 1. handoff
    if it == "HUMAN_ASSISTANCE" or st.neg_streak >= 2 or st.objections >= 3:
        return ["HUMAN_HANDOFF"], "R1_handoff", "HUMAN_HANDOFF"
    # 2. objection after a package
    if it == "PACKAGE_OBJECTION" and st.package_shown:
        acc = ["SHOW_ALTERNATIVE"]
        if not st.known("budget") and st.ask_counts["ASK_BUDGET"] < cfg["simulation"]["max_asks_per_action"]:
            acc.append("ASK_BUDGET")
        return acc, "R2_objection", "SHOW_ALTERNATIVE"
    # 3. booking / acceptance after a package
    if it == "BOOKING_ENQUIRY" and st.package_shown:
        return ["SEND_QUOTATION"], "R3_quotation", "SEND_QUOTATION"
    # 4. qualified, nothing shown yet
    if st.qualified() and not st.package_shown:
        acc = ["RECOMMEND_PACKAGE"]
        asks = valid_asks(st, cfg)
        for opt in ("EXPLORE_BONDING_ACTIVITIES", "EXPLORE_ACTIVITIES", "EXPLORE_MOTIVATION"):
            if opt in asks:
                acc.append(opt)
                break
        return acc, "R4_recommend", "RECOMMEND_PACKAGE"
    # 4b. follow-up questions / changes after a package was shown
    if st.package_shown:
        return ["RECOMMEND_PACKAGE", "SHOW_ALTERNATIVE"], "R4b_post_package", "RECOMMEND_PACKAGE"
    # 5. first turn without useful info
    if st.turn == 1 and not msg["has_info"]:
        if it == "GREETING":
            return ["OPEN_DISCOVERY"], "R5_open", "OPEN_DISCOVERY"
        acc = ["OPEN_DISCOVERY"] + [a for a in ("EXPLORE_MOTIVATION", "ASK_DESTINATION_STYLE")
                                    if a in valid_asks(st, cfg)]
        return acc, "R5_open", "OPEN_DISCOVERY"
    # 6. ask the next missing item
    asks = valid_asks(st, cfg)
    if asks:
        return asks, "R6_ask", None
    # 7. nothing left to ask: recommend with what we know
    return ["RECOMMEND_PACKAGE"], "R7_fallback_recommend", "RECOMMEND_PACKAGE"


def choose(acc: list[str], default: str | None, style_weights: dict, rng: random.Random) -> str:
    if default is not None:
        return default
    w = [style_weights.get(a, 1) for a in acc]
    return rng.choices(acc, w)[0]


# ----------------------------------------------------------------------------- optional Gemini hook
class GeminiLabeler:
    """Uses Gemini only for turns where the rules give >1 acceptable action. Cached; hard call cap."""

    def __init__(self, cfg):
        g = cfg["gemini"]
        self.key = os.environ.get("GEMINI_API_KEY")
        self.model = g["model"]
        self.cap = g["max_calls"]
        self.cache_p = ROOT / g["cache_file"]
        self.cache = json.loads(self.cache_p.read_text(encoding="utf-8")) if self.cache_p.exists() else {}
        self.calls = 0

    @property
    def available(self):
        return bool(self.key)

    def pick(self, st: SessionState, text: str, acc: list[str]) -> str | None:
        prompt = ("You are a travel sales playbook. Given the session state and the customer's last "
                  "message, choose the single best next action from this list and answer with the "
                  f"action name only: {acc}\nState: {json.dumps(st.snapshot())}\n"
                  f"Previous action: {st.previous_action}\nPackage shown: {st.package_shown}\n"
                  f"Customer: {text}")
        h = hashlib.sha1(prompt.encode()).hexdigest()
        if h in self.cache:
            return self.cache[h]
        if not self.key or self.calls >= self.cap:
            return None
        self.calls += 1
        try:
            url = (f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
                   f"?key={self.key}")
            body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
            req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read())["candidates"][0]["content"]["parts"][0]["text"].strip()
            ans = next((a for a in acc if a in out), None)
        except Exception:
            ans = None
        self.cache[h] = ans
        self.cache_p.parent.mkdir(parents=True, exist_ok=True)
        self.cache_p.write_text(json.dumps(self.cache), encoding="utf-8")
        return ans


assert set(ASK_ACTIONS) <= {"EXPLORE_MOTIVATION", "ASK_BUDGET", "ASK_TRAVEL_DATES", "ASK_DESTINATION_STYLE",
                            "EXPLORE_ACTIVITIES", "EXPLORE_BONDING_ACTIVITIES"}
