import random

from src import export, simulate, validate
from src.common import load_config, norm_text
from src.templates import all_handwritten, generate


import tempfile

_TMP = tempfile.mkdtemp(prefix="myyatra_test_")


def small_cfg(n=25):
    """Small config writing to a temp dir so tests never touch data/."""
    cfg = load_config(small=True)
    cfg["simulation"]["n_conversations"] = n
    for k in ("raw", "interim", "processed", "review"):
        cfg["paths"][k] = f"{_TMP}/{k}"
    return cfg


def test_simulator_output_passes_validate():
    cfg = small_cfg(60)
    conv, single = simulate.build(cfg)
    stats = validate.validate_all(conv, single, cfg)
    assert stats["errors"] == 0
    assert {r["next_best_action"] for r in conv} >= {"RECOMMEND_PACKAGE", "SEND_QUOTATION", "HUMAN_HANDOFF"}


def test_same_seed_same_output():
    a = simulate.build(small_cfg())[0]
    b = simulate.build(small_cfg())[0]
    assert a == b


def test_bio_round_trip():
    cfg = load_config()
    rng = random.Random(11)
    pool = all_handwritten()
    for _ in range(3000):
        m = generate(rng.choice(pool), {}, rng, cfg["noise"])
        toks, tags, offs = export.to_bio(m["text"], m["entities"])
        spans = export.decode_bio(tags, offs)
        want = sorted((e["slot"], e["start"], e["end"]) for e in m["entities"])
        assert sorted((s["slot"], s["start"], s["end"]) for s in spans) == want, (m["text"], tags)


def test_no_leakage_across_splits():
    cfg = small_cfg(60)
    conv, single = simulate.build(cfg)
    export.export_all(conv, single, cfg)
    import csv
    import json
    from src.common import path
    p = path(cfg, "processed")
    splits = json.loads((p / "splits.json").read_text(encoding="utf-8"))
    ids = [c for sp in splits["conversations"].values() for c in sp]
    assert len(ids) == len(set(ids))
    owner = {}
    for sp in ("train", "val", "test"):
        with open(p / f"intent_{sp}.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = norm_text(r["text"])
                assert owner.get(k, sp) == sp
                owner[k] = sp
    for sp in ("train", "val", "test"):
        with open(p / f"nba_{sp}.csv", encoding="utf-8") as f:
            cids = {r["conv_id"] for r in csv.DictReader(f)}
        assert cids <= set(splits["conversations"][sp])


def test_merge_gpu_outputs_uses_paraphrases_and_weak_labels():
    from src.common import path, write_jsonl
    cfg = small_cfg(40)
    for k in ("interim", "processed", "review", "raw"):
        cfg["paths"][k] = f"{_TMP}/gpu_{k}"
    write_jsonl(path(cfg, "interim", "mined_templates.jsonl"), [
        {"id": "m1", "template": "is there a nice hotel in {DESTINATION}", "text": "x", "source": "sgd",
         "original_label": "SearchHotel", "n_placeholders": 1, "kw_intent": "ACCOMMODATION_ENQUIRY"}])
    write_jsonl(path(cfg, "interim", "weak_labels.jsonl"), [
        {"id": "tpl:m1", "kind": "mined", "text": "x", "label": "ACCOMMODATION_ENQUIRY", "score": 0.9,
         "margin": 0.5, "second": "BOOKING_ENQUIRY", "kept": True, "model": "fake"}])
    write_jsonl(path(cfg, "interim", "paraphrased_templates.jsonl"), [
        {"id": "pp-1", "orig_id": "x", "template": "could you tell me what our {BUDGET} budget gets us",
         "intent": "BUDGET_ENQUIRY", "sentiment": "NEUTRAL", "pool": "reply:ASK_BUDGET:direct", "sim": 0.8,
         "source": "paraphrase"},
        {"id": "pp-2", "orig_id": "y", "template": "greetings to the team",
         "intent": "GREETING", "sentiment": "NEUTRAL", "pool": "intent:GREETING", "sim": 0.8,
         "source": "paraphrase"}])
    pools = simulate.Pools(cfg, use_gpu=True)
    assert pools.public_label_source == "zero_shot" and pools.public["ACCOMMODATION_ENQUIRY"]
    assert pools.para["reply:ASK_BUDGET:direct"]
    conv, single = simulate.build(cfg, use_gpu=True)
    assert validate.validate_all(conv, single, cfg)["errors"] == 0
    assert any(r["source"] == "paraphrase" for r in conv + single)
