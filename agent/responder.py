"""Reply writer: turns the chosen action (+ state + package facts) into the agent's message.

Gemini writes the reply when GEMINI_API_KEY is set; otherwise (or on any API error) a template
reply is used. Gemini is told which action to perform and given only catalogue facts, so it
cannot change the decision or invent prices.
"""
from __future__ import annotations

import json
import os
import random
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
class Responder:
    def __init__(self, model: str | None = None, seed: int = 42, use_llm: bool = True):
        self.key = os.environ.get("GEMINI_API_KEY") if use_llm else None
        self.model = os.environ.get("GEMINI_MODEL") or model or "gemini-2.5-flash"
        self.rng = random.Random(seed)
        self.last_error: str | None = None

    @property
    def source(self) -> str:
        return f"gemini:{self.model}" if self.key else "templates"

    def _gemini(self, action, slots, package, quote, history) -> str:
        brief = {"ACTION": action, "ACTION_GOAL": ACTION_GOALS[action],
                 "KNOWN_TRIP_DETAILS": {k: v for k, v in slots.items() if not k.startswith("_") and _known(slots, k)},
                 "PACKAGE": package, "QUOTE": quote}
        contents = [{"role": "user" if h["role"] == "customer" else "model", "parts": [{"text": h["text"]}]}
                    for h in history[-10:]]
        contents.append({"role": "user", "parts": [{"text": "INSTRUCTIONS FOR YOUR NEXT MESSAGE (not from the "
                                                            "customer):\n" + json.dumps(brief, ensure_ascii=False)}]})
        body = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": contents,
                "generationConfig": {"temperature": 0.6, "maxOutputTokens": 300}}
        req = urllib.request.Request(GEMINI_URL.format(model=self.model), json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "x-goog-api-key": self.key})
        with urllib.request.urlopen(req, timeout=30) as r:
            out = json.loads(r.read())
        return out["candidates"][0]["content"]["parts"][0]["text"].strip()

    def write(self, action: str, slots: dict, package: dict | None, quote: dict | None,
              history: list[dict]) -> tuple[str, str]:
        if self.key:
            try:
                return self._gemini(action, slots, package, quote, history), self.source
            except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError) as e:
                detail = e.read().decode()[:200] if isinstance(e, urllib.error.HTTPError) else str(e)
                self.last_error = f"{type(e).__name__}: {detail}"
        return template_reply(action, slots, package, quote, self.rng), "templates"
