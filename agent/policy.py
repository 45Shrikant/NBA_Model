"""Next-best-action policy: the trained NBA classifier, guarded by the playbook.

1. The playbook (src/nba_rules.acceptable) lists the actions that are allowed at this turn.
2. The classifier (models/nba/model.joblib) ranks all actions from the same features it was
   trained on. The highest-ranked *allowed* action is chosen.
3. Without the classifier, the playbook's default (or first allowed ask) is used.
So the model chooses style and order, while the rules stop impossible moves (e.g. a quotation
before any package was shown, or asking for a budget we already know).
"""
from __future__ import annotations

import sys
from pathlib import Path

from src.common import ROOT, SPAN_SLOTS, load_config
from src.nba_rules import acceptable
from src.state import SessionState

NBA_MODEL = ROOT / "models" / "nba" / "model.joblib"


def _featurize():
    sys.path.insert(0, str(ROOT / "train"))
    from train_nba import featurize_rows  # same features as training
    return featurize_rows


class Policy:
    def __init__(self, model_path: Path = NBA_MODEL, cfg: dict | None = None, use_model: bool = True):
        self.cfg = cfg or load_config()
        self.bundle = None
        if use_model and model_path.exists():
            import joblib
            self.bundle = joblib.load(model_path)
            self.featurize_rows = _featurize()

    @property
    def source(self) -> str:
        return "model+playbook" if self.bundle else "playbook"

    def feature_row(self, st: SessionState, nlu, stage: str, text: str) -> dict:
        row = {"customer_message": text, "intent": nlu.intent, "sentiment": nlu.sentiment,
               "travel_motivation": st.slots["travel_motivation"], "travel_type": st.slots["travel_type"],
               "conversation_stage": stage, "previous_action": st.previous_action,
               "missing_information": "|".join(st.missing_information()), "turn": str(st.turn)}
        for s in SPAN_SLOTS:
            row[s] = str(st.slots[s])
        return row

    def rank(self, row: dict) -> list[tuple[str, float]]:
        b = self.bundle
        x = b["dict_vectorizer"].transform(self.featurize_rows([row]))
        if b.get("tfidf") is not None:
            from scipy.sparse import hstack
            x = hstack([x, b["tfidf"].transform([row["customer_message"]])]).tocsr()
        if b.get("dense"):
            x = x.toarray()
        proba = b["model"].predict_proba(x)[0]
        return sorted(zip(b["model"].classes_, proba), key=lambda kv: -kv[1])

    def decide(self, st: SessionState, nlu, stage: str) -> dict:
        allowed, rule, default = acceptable(st, {"intent": nlu.intent, "sentiment": nlu.sentiment,
                                                 "has_info": nlu.has_info}, self.cfg)
        ranked = []
        if self.bundle:
            ranked = self.rank(self.feature_row(st, nlu, stage, nlu.text))
            action = next((str(a) for a, _ in ranked if a in allowed), None)
        else:
            action = None
        if action is None:
            action = default or allowed[0]
        return {"action": action, "allowed": allowed, "rule": rule,
                "model_top3": [(str(a), round(float(p), 3)) for a, p in ranked[:3]], "source": self.source}
