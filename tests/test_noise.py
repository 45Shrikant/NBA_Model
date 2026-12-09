import random

from src.common import load_config, word_tokens
from src.templates import all_handwritten, generate


def test_offsets_valid_after_noise_10k():
    cfg = load_config()
    noise = dict(cfg["noise"])
    noise.update({k: min(1.0, v * 2.5) for k, v in noise.items()})  # stress: more noise than default
    rng = random.Random(7)
    pool = all_handwritten()
    n_ent = 0
    for _ in range(10000):
        e = rng.choice(pool)
        m = generate(e, {}, rng, noise)
        assert m["text"].strip(), e
        for ent in m["entities"]:
            assert m["text"][ent["start"]:ent["end"]] == ent["text"]
            assert ent["text"].strip() and ent["text"] == ent["text"].strip()
            # entity boundaries align with word-token boundaries
            starts = {s for _, s, _ in word_tokens(m["text"])}
            ends = {t for _, _, t in word_tokens(m["text"])}
            assert ent["start"] in starts and ent["end"] in ends, (m["text"], ent)
            n_ent += 1
    assert n_ent > 1000


def test_banks_sizes():
    from src.templates import intent_bank
    for intent, lst in intent_bank().items():
        assert len(lst) >= 30, intent
