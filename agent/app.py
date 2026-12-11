"""Review UI for the MyYatra agent:  streamlit run agent/app.py

Every customer message shows the full pipeline output: intent, sentiment, entities, travel type,
motivation, session state, missing information, stage, previous action, the NBA decision
(model ranking + playbook-allowed actions) and the package / quotation / handoff it triggers.
The agent bubble shows the NBA output itself (no LLM reply).
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from agent.agent import TravelAgent  # noqa: E402
from agent.responder import Responder  # noqa: E402

agent_gemini_status = Responder.gemini_status

st.set_page_config(page_title="MyYatra Agent - Review", page_icon="🧳", layout="wide")

ACTION_TEXT = {
    "OPEN_DISCOVERY": "Open the conversation and ask about the trip",
    "EXPLORE_MOTIVATION": "Ask why they are travelling / what they want from the trip",
    "EXPLORE_ACTIVITIES": "Ask which activities they enjoy",
    "EXPLORE_BONDING_ACTIVITIES": "Ask what the group would enjoy together",
    "ASK_BUDGET": "Ask for the budget",
    "ASK_TRAVEL_DATES": "Ask for travel dates / trip length",
    "ASK_DESTINATION_STYLE": "Ask for destination or kind of place",
    "RECOMMEND_PACKAGE": "Recommend a package",
    "SHOW_ALTERNATIVE": "Show an alternative package",
    "SEND_QUOTATION": "Send the quotation",
    "HUMAN_HANDOFF": "Hand over to a human travel expert",
}
SENT_ICON = {"POSITIVE": "🟢", "NEUTRAL": "⚪", "NEGATIVE": "🔴"}


@st.cache_resource
def get_agent():
    return TravelAgent()  # Gemini replies if GEMINI_API_KEY is in .env, else templates


def fmt(v):
    return "—" if v in (None, "", "UNKNOWN", "NONE") else str(v)


def render_details(out: dict):
    n, pol = out["nlu"], out["policy"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Intent", n["intent"], f"conf {n['intent_conf']:.2f}", delta_color="off")
    c2.metric("Sentiment", f"{SENT_ICON.get(n['sentiment'], '')} {n['sentiment']}",
              f"conf {n['sentiment_conf']:.2f}", delta_color="off")
    c3.metric("Stage", out["stage"], f"turn {out['turn']}", delta_color="off")

    left, right = st.columns(2)
    with left:
        st.markdown("**Entities in this message**")
        if n["entities"]:
            st.dataframe(pd.DataFrame([{"slot": e["slot"], "text": e["text"], "normalized": str(e["value"])}
                                       for e in n["entities"]]), hide_index=True, width='stretch')
        else:
            st.caption("none")
        st.markdown(f"**Travel type:** {fmt(n['travel_type'])} &nbsp;·&nbsp; **Motivation:** "
                    f"{fmt(n['travel_motivation'])}")
        st.markdown("**Session state after this message**")
        st.dataframe(pd.DataFrame([{"slot": k, "value": fmt(v)} for k, v in out["state"].items()]),
                     hide_index=True, width='stretch')
        st.markdown("**Missing information:** " + (", ".join(out["missing"]) or "nothing"))
    with right:
        st.markdown(f"**Previous action:** {out['previous_action']}")
        st.markdown(f"**Next best action:** `{out['action']}`")
        st.markdown(f"**Playbook rule:** {pol['rule']}")
        st.markdown("**Allowed by playbook:** " + ", ".join(f"`{a}`" for a in pol["allowed"]))
        if pol["model_top3"]:
            st.markdown("**NBA model ranking (top 3)**")
            st.dataframe(pd.DataFrame([{"action": a, "probability": round(p, 3),
                                        "allowed": "yes" if a in pol["allowed"] else "no"}
                                       for a, p in pol["model_top3"]]), hide_index=True, width='stretch')
        st.caption(f"decision: {pol['source']} · NLU: " + ", ".join(f"{k}={v}" for k, v in n["sources"].items()))


def render_agent(out: dict, show_reply: bool):
    if not out.get("action"):
        st.info(out["reply"])
        return
    a = out["action"]
    st.markdown(f"### ➡️ {a}")
    st.caption(ACTION_TEXT.get(a, ""))
    if out.get("package"):
        p = out["package"]
        st.success(f"**{p['name']}** · {p['destination']} · {p['duration']} · {p['price_per_person']} per person · "
                   f"{p['stay']} stay  \nWhy: {', '.join(p['why_it_fits']) or '—'}  \n"
                   f"Includes: {', '.join(p['inclusions'])}")
    if out.get("quote"):
        q = out["quote"]
        st.success(f"Quotation **{q['quote_id']}**: {q['package']} · {q['duration']} · {q['price_per_person']} per person")
    if out.get("handoff"):
        st.warning("Conversation handed over to a human travel expert (trip details passed on).")
    if show_reply:
        src = out.get("reply_source", "")
        label = "Gemini" if src.startswith("gemini") else "template"
        st.markdown(f"💬 {out['reply']}")
        note = f"reply written by {label}" + (f" ({src.split(':', 1)[1]})" if label == "Gemini" else "")
        if out.get("reply_error"):
            note += f" · Gemini unavailable, used template: {out['reply_error']}"
        st.caption(note)


agent = get_agent()
if "session" not in st.session_state:
    st.session_state.session = agent.session()
    st.session_state.turns = []

with st.sidebar:
    st.header("🧳 MyYatra agent")
    status = agent.status()
    st.markdown("**Components**")
    for k, v in status.items():
        st.markdown(f"- {k}: `{v}`")
    for m, state in agent_gemini_status().items():
        (st.warning if state != "available" else st.caption)(f"Gemini {m}: {state}")
    for k, e in agent.nlu.load_errors.items():
        st.error(f"{k} model failed to load, using rules: {e}")
    if st.button("🔄 New conversation", width='stretch'):
        st.session_state.session = agent.session()
        st.session_state.turns = []
        st.rerun()
    show_details = st.toggle("Show analysis under every message", value=True)
    show_reply = st.toggle("Show agent reply (natural language)", value=True)
    s = st.session_state.session
    st.markdown("**Current trip details**")
    st.json({k: v for k, v in s.state.slots.items() if v != "UNKNOWN"} or {})
    st.markdown("**Missing:** " + (", ".join(s.state.missing_information()) or "nothing"))
    if s.shown:
        st.markdown("**Packages shown:** " + ", ".join(s.shown))
    if st.session_state.turns:
        log = [{"customer": t["you"], **t["out"]} for t in st.session_state.turns]
        st.download_button("⬇️ Download conversation log (JSON)", json.dumps(log, indent=1, ensure_ascii=False, default=str),
                           file_name="myyatra_conversation.json", width='stretch')

st.title("MyYatra Agent: NLU + Next Best Action")
st.caption("Type as a customer. Each turn shows what the models understood and the action the agent picks.")

for t in st.session_state.turns:
    with st.chat_message("user"):
        st.write(t["you"])
    with st.chat_message("assistant"):
        render_agent(t["out"], show_reply)
        if show_details and t["out"].get("action"):
            with st.expander("Analysis of this message", expanded=True):
                render_details(t["out"])

if text := st.chat_input("e.g. planning a goa trip with my wife in december"):
    out = st.session_state.session.reply(text)
    st.session_state.turns.append({"you": text, "out": out})
    st.rerun()
