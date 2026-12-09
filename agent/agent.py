"""MyYatra agent: one customer message in, one agent reply (+ full trace) out.

    customer text
      -> NLU (intent, sentiment, entities, travel_type, motivation)      agent/nlu.py
      -> session state merge + stage                                    src/state.py
      -> next best action (classifier guarded by the playbook)          agent/policy.py
      -> package match / quotation / handoff summary                    agent/catalog.py
      -> reply text (Gemini or templates)                               agent/responder.py
"""
from __future__ import annotations

import hashlib
import os
import re

from src.common import ROOT
from src.state import SessionState, extractions_from_message

from .catalog import Catalog
from .nlu import NLU
from .policy import Policy
from .responder import Responder, money, pkg_facts

PRICE_WORDS = re.compile(r"\b(expensive|costly|cheaper|price|budget|afford|pricey|too much|over)\b", re.I)


def load_dotenv(path=ROOT / ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines); existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class TravelAgent:
    """Holds the shared components; create one Session per conversation."""

    def __init__(self, use_models: bool = True, use_llm: bool = True, catalog: Catalog | None = None):
        load_dotenv()
        self.nlu = NLU(use_models=use_models)
        self.policy = Policy(use_model=use_models)
        self.catalog = catalog or Catalog()
        self.use_llm = use_llm

    def status(self) -> dict:
        return {**{f"nlu_{k}": v for k, v in self.nlu.status().items()}, "nba": self.policy.source,
                "reply": Responder(use_llm=self.use_llm).source, "packages": len(self.catalog.packages)}

    def session(self) -> "Session":
        return Session(self)


class Session:
    def __init__(self, agent: TravelAgent):
        self.agent = agent
        self.state = SessionState()
        self.responder = Responder(use_llm=agent.use_llm)
        self.history: list[dict] = []
        self.shown: list[str] = []        # package ids shown, in order
        self.current: dict | None = None  # package currently on the table
        self.quote: dict | None = None
        self.closed = False

    # ------------------------------------------------------------------ helpers
    def _pick_package(self, action: str, text: str):
        cat, slots = self.agent.catalog, self.state.slots
        if action == "SHOW_ALTERNATIVE":
            cheaper = self.current["price_pp"] if (self.current and PRICE_WORDS.search(text)) else None
            return cat.best(slots, exclude=self.shown, cheaper_than=cheaper)
        m = cat.best(slots)
        if self.current and m and m.package["id"] != self.current["id"] and not self.state.changed_slots:
            return cat.best(slots, exclude=[p for p in self.shown if p != self.current["id"]])
        return m

    def _make_quote(self) -> dict | None:
        p = self.current
        if not p:
            return None
        qid = "MY-" + hashlib.sha1(f"{p['id']}|{sorted(self.state.slots.items())}".encode()).hexdigest()[:8].upper()
        s = self.state.slots
        return {"quote_id": qid, "package": p["name"], "package_id": p["id"],
                "price_per_person": money(p["price_pp"]), "duration": f"{p['nights'] + 1}D/{p['nights']}N",
                "travel_dates": s["travel_dates"], "travel_type": s["travel_type"],
                "inclusions": p["inclusions"], "note": "Final price confirmed by a travel expert."}

    def handoff_summary(self) -> dict:
        return {"trip_details": dict(self.state.slots), "packages_shown": list(self.shown),
                "objections": self.state.objections, "last_sentiment": self.state.last_sentiment,
                "transcript": list(self.history)}

    # ------------------------------------------------------------------ main step
    def reply(self, text: str) -> dict:
        if self.closed:
            msg = "A MyYatra travel expert is already on this conversation and will reach out shortly."
            return {"reply": msg, "action": None, "closed": True}
        st = self.state
        prev_action = st.previous_action
        nlu = self.agent.nlu(text)
        st.merge(extractions_from_message(nlu.entities, nlu.travel_type, nlu.travel_motivation))
        st.observe(nlu.intent, nlu.sentiment)
        stage = st.conversation_stage()
        decision = self.agent.policy.decide(st, nlu, stage)
        action = decision["action"]

        package, match_reasons, quote, handoff = None, [], None, None
        if action in ("RECOMMEND_PACKAGE", "SHOW_ALTERNATIVE"):
            m = self._pick_package(action, text)
            if m:
                self.current = m.package
                if m.package["id"] not in self.shown:
                    self.shown.append(m.package["id"])
                package, match_reasons = m.package, m.reasons
        elif action == "SEND_QUOTATION":
            quote = self.quote = self._make_quote()
            self.closed = True
        elif action == "HUMAN_HANDOFF":
            handoff = self.handoff_summary()
            self.closed = True

        self.history.append({"role": "customer", "text": text})
        reply, reply_src = self.responder.write(action, {**st.slots, "_negative": nlu.sentiment == "NEGATIVE"},
                                                pkg_facts(package, match_reasons), quote, self.history)
        self.history.append({"role": "agent", "text": reply})
        st.apply_action(action)
        return {
            "turn": st.turn, "reply": reply, "action": action, "stage": stage, "closed": self.closed,
            "previous_action": prev_action,
            "nlu": {"intent": nlu.intent, "intent_conf": nlu.intent_conf, "sentiment": nlu.sentiment,
                    "sentiment_conf": nlu.sentiment_conf, "sources": nlu.sources,
                    "entities": [{k: e[k] for k in ("slot", "text", "value")} for e in nlu.entities],
                    "travel_type": nlu.travel_type, "travel_motivation": nlu.travel_motivation},
            "state": dict(st.slots), "missing": st.missing_information(),
            "policy": {k: decision[k] for k in ("allowed", "rule", "model_top3", "source")},
            "package_id": package["id"] if package else None,
            "package": pkg_facts(package, match_reasons) if package else None, "quote": quote, "handoff": handoff,
            "reply_source": reply_src, "reply_error": self.responder.last_error,
        }
