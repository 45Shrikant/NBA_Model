import random

from src import slots
from src.common import SPAN_SLOTS


def test_gazetteer_sizes():
    assert len(slots.destinations()) >= 110
    assert len(slots.activities()) >= 55
    assert len(slots.accommodations()) >= 25


def test_samplers_return_surface_and_value():
    rng = random.Random(0)
    for slot in SPAN_SLOTS:
        for _ in range(200):
            surf, val = slots.sample(slot, rng)
            assert surf.strip() and val is not None


def test_template_segments_offsets():
    rng = random.Random(1)
    for _ in range(500):
        segs, meta = slots.render_template("{GROUP} want {DURATION} in {DESTINATION} under {BUDGET} in {DATES}",
                                           {}, rng)
        text, ents = slots.segments_to_text(segs)
        assert len(ents) == 4
        for e in ents:
            assert text[e["start"]:e["end"]] == e["text"]
        assert meta["travel_type"] != "NONE"
