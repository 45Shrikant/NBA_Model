"""Agent tests: rule NLU + playbook + templates (no trained models, no API key) so they are deterministic."""
import pytest

from agent import normalize as nz
from agent.agent import TravelAgent
from agent.catalog import Catalog, score


@pytest.fixture(scope="module")
def agent():
    return TravelAgent(use_models=False, use_llm=False)


@pytest.mark.parametrize("slot,text,value", [
    ("budget", "45k", 45000), ("budget", "₹1,20,000", 120000), ("budget", "1.5 lakh", 150000),
    ("budget", "Rs 30k per person", 30000), ("budget", "2L", 200000),
    ("duration", "4 nights", 5), ("duration", "5D/4N", 5), ("duration", "a week", 7),
    ("duration", "long weekend", 3), ("duration", "two weeks", 14),
    ("travel_dates", "december end", "December (late)"), ("travel_dates", "10-15 Dec", "December 10-15"),
    ("travel_dates", "next month", "NEXT_MONTH"), ("travel_dates", "diwali holidays", "Diwali"),
    ("destination", "north goa", "Goa"), ("destination", "a hill station", "STYLE:HILLS"),
    ("preferred_activities", "scuba", "scuba diving"), ("accommodation_preference", "5-star hotel", "5_STAR"),
])
def test_normalize(slot, text, value):
    assert nz.normalize(slot, text) == value


def test_rule_extract_offsets():
    t = "goa for 5 days in december, budget 40k, beach resort"
    ents = nz.rule_extract(t)
    assert {e["slot"] for e in ents} == {"destination", "duration", "travel_dates", "budget",
                                         "accommodation_preference"}
    assert all(t[e["start"]:e["end"]] == e["text"] for e in ents)


def test_may_as_verb_is_not_a_date():
    assert not any(e["slot"] == "travel_dates" for e in nz.rule_extract("we may go somewhere"))
    assert any(e["slot"] == "travel_dates" for e in nz.rule_extract("trip in may"))


def test_happy_path_ends_in_quotation(agent):
    s = agent.session()
    acts = [s.reply(t)["action"] for t in [
        "hi", "trip to goa with my wife", "budget 40k per person", "december end for 5 days",
        "looks good, book it"]]
    assert acts[0] == "OPEN_DISCOVERY"
    assert "RECOMMEND_PACKAGE" in acts
    assert acts[-1] == "SEND_QUOTATION"
    assert s.quote and s.quote["package_id"] in s.shown and s.closed


def test_no_quotation_before_a_package(agent):
    s = agent.session()
    out = s.reply("book a trip for me")
    assert out["action"] != "SEND_QUOTATION"


def test_objection_shows_a_different_cheaper_package(agent):
    s = agent.session()
    s.reply("goa with friends, 5 days in december, budget 50k")
    first = s.current
    if s.state.previous_action != "RECOMMEND_PACKAGE":
        s.reply("we like beach and nightlife")
        first = s.current
    assert first is not None
    out = s.reply("too expensive, anything cheaper?")
    assert out["action"] == "SHOW_ALTERNATIVE"
    assert s.current["id"] != first["id"] and s.current["price_pp"] < first["price_pp"]


def test_human_request_hands_off(agent):
    s = agent.session()
    out = s.reply("can I talk to a human please")
    assert out["action"] == "HUMAN_HANDOFF" and out["handoff"] and s.closed


def test_two_negative_turns_hand_off(agent):
    s = agent.session()
    s.reply("this is useless")
    assert s.reply("worst service, so annoying")["action"] == "HUMAN_HANDOFF"


def test_known_slot_is_not_asked_again(agent):
    s = agent.session()
    s.reply("hello")
    for t in ["budget 30k", "kerala", "any activities?"]:
        out = s.reply(t)
        assert out["action"] != "ASK_BUDGET"


def test_catalog_prefers_destination_and_budget():
    cat = Catalog()
    m = cat.best({"destination": "Goa", "budget": 20000, "duration": 5, "travel_dates": "December",
                  "preferred_activities": "UNKNOWN", "accommodation_preference": "UNKNOWN",
                  "travel_type": "COUPLE"})
    assert m.package["destination"] == "Goa" and m.package["price_pp"] <= 20000
    assert score(m.package, {"budget": 5000}).score < score(m.package, {"budget": 50000}).score
