"""Chat with the MyYatra agent in the terminal.

    python -m agent.cli              # chat; every turn prints intent, sentiment, entities, state,
                                     # missing info, stage and the next best action
    python -m agent.cli --no-llm     # template replies only (skip Gemini even if .env has a key)
    python -m agent.cli --no-models  # rule-based NLU / playbook only (no trained models)

Commands inside the chat: /new (restart), /state, /quit
"""
from __future__ import annotations

import argparse
import json
import sys

from .agent import TravelAgent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="template replies only, skip Gemini")
    ap.add_argument("--no-models", action="store_true")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdin.reconfigure(encoding="utf-8")
    except Exception:
        pass
    agent = TravelAgent(use_models=not a.no_models, use_llm=not a.no_llm)
    for k, e in agent.nlu.load_errors.items():
        print(f"WARNING: {k} model failed to load, using rules: {e}")
    print("components:", json.dumps(agent.status()))
    s = agent.session()
    print("MyYatra agent ready. Type /quit to exit, /new to restart.\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/new":
            s = agent.session()
            print("(new conversation)\n")
            continue
        if text == "/state":
            print(json.dumps(s.state.slots, indent=1, ensure_ascii=False))
            continue
        out = s.reply(text)
        show(out)


def _f(v):
    return "-" if v in (None, "", "UNKNOWN", "NONE") else str(v)


def show(out: dict) -> None:
    if not out.get("action"):
        print(f"agent> {out['reply']}\n")
        return
    n, pol = out["nlu"], out["policy"]
    ents = ", ".join(f"{e['slot']}='{e['text']}'->{e['value']}" for e in n["entities"]) or "none"
    print(f"  intent      : {n['intent']} ({n['intent_conf']:.2f})")
    print(f"  sentiment   : {n['sentiment']} ({n['sentiment_conf']:.2f})")
    print(f"  entities    : {ents}")
    print(f"  travel type : {_f(n['travel_type'])}   motivation: {_f(n['travel_motivation'])}")
    print(f"  state       : " + ", ".join(f"{k}={_f(v)}" for k, v in out["state"].items()))
    print(f"  missing     : {', '.join(out['missing']) or 'nothing'}")
    print(f"  stage       : {out['stage']}   turn: {out['turn']}   previous action: {out['previous_action']}")
    print(f"  rule        : {pol['rule']}   allowed: {', '.join(pol['allowed'])}")
    if pol["model_top3"]:
        print("  model top-3 : " + ", ".join(f"{x} {p:.3f}" for x, p in pol["model_top3"]))
    print(f"agent> NEXT BEST ACTION: {out['action']}")
    if out.get("package"):
        pk = out["package"]
        print(f"       package: {pk['name']} | {pk['duration']} | {pk['price_per_person']} pp | "
              f"why: {', '.join(pk['why_it_fits']) or '-'}")
    if out.get("quote"):
        print(f"       quotation: {out['quote']['quote_id']} - {out['quote']['package']} {out['quote']['price_per_person']} pp")
    if out.get("handoff"):
        print("       handed over to a human expert")
    src = out.get("reply_source", "templates")
    print(f"agent says> {out['reply']}")
    print(f"       (reply by {src}" + (f"; Gemini unavailable: {out['reply_error']}" if out.get("reply_error") else "") + ")")
    if out.get("closed"):
        print("  (conversation closed - /new to start again)")
    print()


if __name__ == "__main__":
    main()
