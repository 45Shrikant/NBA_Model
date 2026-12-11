"""Reply writer: turns the chosen action (+ state + package facts) into the agent's message.

Gemini writes the reply when GEMINI_API_KEY is set (.env). If Gemini is not configured, out of
free-tier quota, slow or failing, the template reply is used instead and that model is paused for a
cooldown, so the agent keeps working at full speed. Gemini is told which action to perform and given only catalogue facts, so it
cannot change the decision or invent prices.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request

from src.common import UNKNOWN

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

ACTION_GOALS = {
    "OPEN_DISCOVERY": "Greet warmly and ask an open question about the trip they have in mind.",
    "EXPLORE_MOTIVATION": "Ask what the trip is for or what they want to feel (relax, adventure, celebrate...).",
    "EXPLORE_ACTIVITIES": "Ask what activities or experiences they enjoy on a holiday.",
    "EXPLORE_BONDING_ACTIVITIES": "Ask what the group would enjoy doing together.",
    "ASK_BUDGET": "Ask for their approximate budget per person.",
    "ASK_TRAVEL_DATES": "Ask when they want to travel and for how many days (only ask for what is missing).",
    "ASK_DESTINATION_STYLE": "Ask where they would like to go, or what kind of place (beach, hills, heritage...).",
    "RECOMMEND_PACKAGE": "Recommend the package given in PACKAGE, briefly saying why it fits, and ask if they like it.",
    "SHOW_ALTERNATIVE": "Acknowledge their concern and offer the alternative package given in PACKAGE.",
    "SEND_QUOTATION": "Confirm you are sending the quotation in QUOTE and say a travel expert will help complete "
                      "the booking.",
    "HUMAN_HANDOFF": "Apologise if they were unhappy and say a human travel expert will take over shortly.",
}

SYSTEM = (
    "You are the MyYatra travel assistant, a friendly sales agent for an Indian travel company. "
    "Write the next agent message in natural Indian English, at most 3 short sentences, no markdown "
    "headings, at most one emoji. Perform ONLY the ACTION described. Do not ask for anything the "
    "action does not ask for. Use only the facts in PACKAGE and QUOTE: never invent prices, discounts, "
    "dates, inclusions or availability. Prices are in INR per person.")


def money(v) -> str:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return str(v)
    s = str(n)
    if len(s) <= 3:
        return "₹" + s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return "₹" + ",".join(([head] if head else []) + parts) + "," + tail


def pkg_facts(p: dict | None, reasons=()) -> dict | None:
    if not p:
        return None
    return {"name": p["name"], "destination": p["destination"], "duration": f"{p['nights'] + 1}D/{p['nights']}N",
            "price_per_person": money(p["price_pp"]), "stay": p["stay"].replace("_", " ").lower(),
            "activities": p["activities"], "inclusions": p["inclusions"], "why_it_fits": list(reasons)}


# ----------------------------------------------------------------------------- template fallback
def _known(slots, k):
    v = slots.get(k)
    return v not in (None, "", UNKNOWN, "NONE")


def template_reply(action: str, slots: dict, package: dict | None, quote: dict | None, rng: random.Random) -> str:
    dest = slots.get("destination")
    where = (f" to {dest}" if _known(slots, "destination") and not str(dest).startswith("STYLE:") else "")
    if action == "OPEN_DISCOVERY":
        return rng.choice(["Hi! Welcome to MyYatra 😊 What kind of trip are you planning?",
                           "Hello! Happy to help you plan a holiday. Where are you thinking of going, and who's travelling?"])
    if action == "EXPLORE_MOTIVATION":
        return rng.choice([f"Lovely! What's the occasion for this trip{where}: relaxing, adventure or a celebration?",
                           "What are you hoping to get from this holiday: some rest, adventure, or something special?"])
    if action in ("EXPLORE_ACTIVITIES", "EXPLORE_BONDING_ACTIVITIES"):
        who = "all of you" if action == "EXPLORE_BONDING_ACTIVITIES" else "you"
        return f"What would {who} love to do there: beaches, sightseeing, adventure sports or just relaxing?"
    if action == "ASK_BUDGET":
        return rng.choice([f"{'Great choice' + where if where else 'Sounds lovely'}! What budget per person should I plan around?",
                           "To suggest the right options, roughly what budget per person do you have in mind?"])
    if action == "ASK_TRAVEL_DATES":
        if _known(slots, "travel_dates") and not _known(slots, "duration"):
            return "How many days would you like the trip to be?"
        if _known(slots, "duration") and not _known(slots, "travel_dates"):
            return "Which month or dates are you planning to travel?"
        return "When are you planning to travel, and for how many days?"
    if action == "ASK_DESTINATION_STYLE":
        return "Do you have a place in mind? Or tell me the kind of place you like: beach, hills, heritage, wildlife..."
    if action in ("RECOMMEND_PACKAGE", "SHOW_ALTERNATIVE") and package:
        why = "; ".join(package["why_it_fits"][:3])
        lead = ("No problem, here's another option: " if action == "SHOW_ALTERNATIVE"
                else "I'd recommend our ")
        return (f"{lead}{package['name']} ({package['duration']}, {package['price_per_person']} per person, "
                f"{package['stay']} stay){' - ' + why if why else ''}. It includes "
                f"{', '.join(package['inclusions'])}. Shall I go ahead with this one?")
    if action in ("RECOMMEND_PACKAGE", "SHOW_ALTERNATIVE"):
        return "Let me check a few more options for you. Could you tell me a bit more about what you'd like?"
    if action == "SEND_QUOTATION" and quote:
        return (f"Wonderful! I've prepared quotation {quote['quote_id']} for {quote['package']} "
                f"({quote['price_per_person']} per person). A MyYatra travel expert will contact you to "
                f"confirm traveller details and complete the booking.")
    if action == "HUMAN_HANDOFF" and not slots.get("_negative"):
        return "Sure! I'm connecting you to one of our MyYatra travel experts, who will take over right away."
    if action == "HUMAN_HANDOFF":
        return "I'm sorry for the trouble. I'm connecting you to one of our travel experts, who will take over right away."
    return "Could you tell me a little more about your plans?"


# ----------------------------------------------------------------------------- Gemini
# Free-tier keys run out (HTTP 429 RESOURCE_EXHAUSTED). A model that fails is put on cooldown so
# the next messages go straight to templates instead of waiting on the API again; it is retried
# automatically when the cooldown ends. The cooldown is shared by all sessions in the process.
_COOLDOWN_UNTIL: dict[str, float] = {}   # model -> time.time() when it may be tried again
_LAST_FAILURE: dict[str, str] = {}       # model -> short reason


def _cooldown_seconds(status: int | None, body: str) -> float:
    if status == 429 or "RESOURCE_EXHAUSTED" in body:
        if "PerDay" in body or "per day" in body.lower():
            return 3600.0                                   # daily quota: try again in an hour
        m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body)
        return min(max(float(m.group(1)) if m else 60.0, 10.0), 600.0)
    if status in (400, 401, 403, 404):
        return 1800.0                                       # bad key / model name: no point retrying soon
    return 30.0                                             # timeout, network, 5xx, empty answer


class Responder:
    def __init__(self, model: str | None = None, seed: int = 42, use_llm: bool = True):
        self.key = (os.environ.get("GEMINI_API_KEY") or "").strip() if use_llm else ""
        primary = os.environ.get("GEMINI_MODEL") or model or "gemini-2.5-flash"
        fallback = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite").strip()
        self.models = [primary] + ([fallback] if fallback and fallback != primary else [])
        self.timeout = float(os.environ.get("GEMINI_TIMEOUT", "12"))
        self.rng = random.Random(seed)
        self.last_error: str | None = None

    @property
    def source(self) -> str:
        return f"gemini:{self.models[0]}" if self.key else "templates"

    @staticmethod
    def gemini_status() -> dict:
        """model -> 'available' or 'cooling down Ns (reason)'; for the UI."""
        now = time.time()
        return {m: (f"cooling down {int(t - now)}s ({_LAST_FAILURE.get(m, '')})" if t > now else "available")
                for m, t in _COOLDOWN_UNTIL.items()}

    def _gemini(self, model, action, slots, package, quote, history) -> str:
        brief = {"ACTION": action, "ACTION_GOAL": ACTION_GOALS[action],
                 "KNOWN_TRIP_DETAILS": {k: v for k, v in slots.items() if not k.startswith("_") and _known(slots, k)},
                 "PACKAGE": package, "QUOTE": quote}
        contents = [{"role": "user" if h["role"] == "customer" else "model", "parts": [{"text": h["text"]}]}
                    for h in history[-10:]]
        contents.append({"role": "user", "parts": [{"text": "INSTRUCTIONS FOR YOUR NEXT MESSAGE (not from the "
                                                            "customer):\n" + json.dumps(brief, ensure_ascii=False)}]})
        gen = {"temperature": 0.6, "maxOutputTokens": 400}
        if "2.5-flash" in model:  # no hidden "thinking" tokens: faster, cheaper, and the reply is not cut off
            gen["thinkingConfig"] = {"thinkingBudget": 0}
        body = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": contents, "generationConfig": gen}
        req = urllib.request.Request(GEMINI_URL.format(model=model), json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "x-goog-api-key": self.key})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read())
        parts = (out.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise ValueError(f"empty answer (finishReason={(out.get('candidates') or [{}])[0].get('finishReason')})")
        return text

    def write(self, action: str, slots: dict, package: dict | None, quote: dict | None,
              history: list[dict]) -> tuple[str, str]:
        """Gemini reply, or the template reply if Gemini is off, out of quota or failing. Never raises."""
        self.last_error = None
        if self.key:
            errors = []
            for model in self.models:
                if _COOLDOWN_UNTIL.get(model, 0) > time.time():
                    errors.append(f"{model}: {self.gemini_status().get(model)}")
                    continue
                try:
                    text = self._gemini(model, action, slots, package, quote, history)
                    _COOLDOWN_UNTIL.pop(model, None)
                    return text, f"gemini:{model}"
                except Exception as e:  # noqa: BLE001 - any failure must fall back, never break the chat
                    status = getattr(e, "code", None) if isinstance(e, urllib.error.HTTPError) else None
                    try:
                        body = e.read().decode("utf-8", "replace") if isinstance(e, urllib.error.HTTPError) else str(e)
                    except Exception:  # noqa: BLE001
                        body = str(e)
                    reason = ("quota exhausted" if status == 429 or "RESOURCE_EXHAUSTED" in body
                              else f"HTTP {status}" if status else type(e).__name__)
                    _COOLDOWN_UNTIL[model] = time.time() + _cooldown_seconds(status, body)
                    _LAST_FAILURE[model] = reason
                    errors.append(f"{model}: {reason}")
            self.last_error = "; ".join(errors)
        return template_reply(action, slots, package, quote, self.rng), "templates"
