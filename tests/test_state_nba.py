import random

from src.common import load_config
from src.nba_rules import acceptable, choose, valid_asks
from src.state import SessionState

CFG = load_config()


def msg(intent="TRIP_PLANNING", sentiment="NEUTRAL", has_info=True):
    return {"intent": intent, "sentiment": sentiment, "has_info": has_info}


def qualified_state():
    st = SessionState()
    st.merge({"budget": 40000, "travel_dates": "January", "duration": 5, "destination": "Goa"})
    return st


def test_merge_never_overwrites_with_unknown():
    st = SessionState()
    st.merge({"budget": 40000, "destination": "Goa"})
    st.merge({"budget": "UNKNOWN", "destination": None, "travel_type": "NONE"})
    assert st.slots["budget"] == 40000 and st.slots["destination"] == "Goa"
    st.merge({"budget": 50000})
    assert st.slots["budget"] == 50000
    st.merge({"preferred_activities": ["trekking"]})
    st.merge({"preferred_activities": ["camping"]})
    assert st.slots["preferred_activities"] == "camping; trekking"


def test_r1_handoff_human_and_neg_streak_and_third_objection():
    st = SessionState(); st.observe("HUMAN_ASSISTANCE", "NEUTRAL")
    assert acceptable(st, msg("HUMAN_ASSISTANCE"), CFG)[1] == "R1_handoff"
    st = SessionState(); st.observe("TRIP_PLANNING", "NEGATIVE"); st.observe("BUDGET_ENQUIRY", "NEGATIVE")
    assert acceptable(st, msg("BUDGET_ENQUIRY", "NEGATIVE"), CFG)[0] == ["HUMAN_HANDOFF"]
    st = qualified_state(); st.apply_action("RECOMMEND_PACKAGE")
    for _ in range(3):
        st.observe("PACKAGE_OBJECTION", "NEGATIVE"); st.neg_streak = 0
    assert acceptable(st, msg("PACKAGE_OBJECTION", "NEGATIVE"), CFG)[1] == "R1_handoff"


def test_r2_objection_shows_alternative():
    st = SessionState(); st.merge({"destination": "Goa"}); st.apply_action("RECOMMEND_PACKAGE")
    st.observe("PACKAGE_OBJECTION", "NEGATIVE")
    acc, rule, default = acceptable(st, msg("PACKAGE_OBJECTION", "NEGATIVE"), CFG)
    assert rule == "R2_objection" and default == "SHOW_ALTERNATIVE" and "ASK_BUDGET" in acc
    assert st.conversation_stage() == "OBJECTION_HANDLING"


def test_r3_quotation():
    st = qualified_state(); st.apply_action("RECOMMEND_PACKAGE"); st.observe("BOOKING_ENQUIRY", "POSITIVE")
    assert acceptable(st, msg("BOOKING_ENQUIRY", "POSITIVE"), CFG)[0] == ["SEND_QUOTATION"]
    assert st.conversation_stage() == "CONVERSION"


def test_r4_recommend_and_r4b_post_package():
    st = qualified_state(); st.observe("BUDGET_ENQUIRY", "NEUTRAL")
    acc, rule, _ = acceptable(st, msg("BUDGET_ENQUIRY"), CFG)
    assert rule == "R4_recommend" and acc[0] == "RECOMMEND_PACKAGE"
    assert st.conversation_stage() == "RECOMMENDATION"
    st.apply_action("RECOMMEND_PACKAGE"); st.observe("INFORMATION_REQUEST", "NEUTRAL")
    assert acceptable(st, msg("INFORMATION_REQUEST"), CFG)[1] == "R4b_post_package"


def test_r5_open_discovery():
    st = SessionState(); st.observe("GREETING", "NEUTRAL")
    assert acceptable(st, msg("GREETING", has_info=False), CFG)[0] == ["OPEN_DISCOVERY"]
    assert st.conversation_stage() == "DISCOVERY"


def test_r6_asks_and_reask_limit_and_r7():
    st = SessionState(); st.merge({"travel_type": "FAMILY", "destination": "Goa", "budget": 40000})
    st.observe("BUDGET_ENQUIRY", "NEUTRAL")
    acc, rule, default = acceptable(st, msg("BUDGET_ENQUIRY"), CFG)
    assert rule == "R6_ask" and default is None
    assert "ASK_TRAVEL_DATES" in acc and "EXPLORE_BONDING_ACTIVITIES" in acc and "ASK_BUDGET" not in acc
    assert st.conversation_stage() == "QUALIFICATION"
    lab = choose(acc, default, CFG["simulation"]["sales_styles"]["dates_first"], random.Random(0))
    assert lab in acc
    st.apply_action("ASK_TRAVEL_DATES"); st.apply_action("ASK_TRAVEL_DATES")
    assert "ASK_TRAVEL_DATES" not in valid_asks(st, CFG)  # asked twice -> move on
    st2 = SessionState()
    for a in ["EXPLORE_MOTIVATION", "ASK_BUDGET", "ASK_TRAVEL_DATES", "ASK_DESTINATION_STYLE", "EXPLORE_ACTIVITIES"]:
        st2.apply_action(a); st2.apply_action(a)
    st2.observe("TRIP_PLANNING", "NEUTRAL"); st2.turn = 5
    assert acceptable(st2, msg(), CFG)[1] == "R7_fallback_recommend"
