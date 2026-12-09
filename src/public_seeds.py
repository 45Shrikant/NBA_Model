"""Load and filter public datasets into data/raw/public_seeds.jsonl.

Every loader is wrapped: if a dataset fails to load it is skipped and logged; the
pipeline never blocks on downloads. Output fields:
  id, text, source, original_label, original_slots [{slot, text, start, end}]
"""
from __future__ import annotations

import json

from .common import log, path, rng_for, write_jsonl

HF_CACHE = None  # set in build()

CLINC_KEEP = {
    "book_hotel", "book_flight", "travel_suggestion", "travel_alert", "travel_notification",
    "carry_on", "plug_type", "international_visa", "vaccines", "exchange_rate", "greeting",
    "car_rental", "timezone", "weather",
}
MASSIVE_KEEP = {"transport_ticket", "transport_query", "recommendation_locations",
                "recommendation_events", "general_greet"}
MWOZ_SERVICES = {"hotel", "attraction", "train"}
SGD_SERVICE_PREFIX = ("Hotels_", "Travel_", "Flights_", "Homes_")


def _load(repo, **kw):
    from datasets import load_dataset
    return load_dataset(repo, cache_dir=HF_CACHE, **kw)


def load_clinc(limit, rng):
    ds = _load("clinc/clinc_oos", name="plus", split="train")
    names = ds.features["intent"].names
    rows = [{"text": r["text"], "source": "clinc150", "original_label": names[r["intent"]],
             "original_slots": []} for r in ds if names[r["intent"]] in CLINC_KEEP]
    return rows


def _parse_massive_annot(annot: str):
    """'book a train to [place_name : delhi] on [date : friday]' -> text, spans"""
    text, spans, i = "", [], 0
    while i < len(annot):
        if annot[i] == "[":
            j = annot.index("]", i)
            slot, val = [p.strip() for p in annot[i + 1:j].split(":", 1)]
            spans.append({"slot": slot, "text": val, "start": len(text), "end": len(text) + len(val)})
            text += val
            i = j + 1
        else:
            text += annot[i]
            i += 1
    return text, spans


def load_massive(limit, rng):
    ds = _load("AmazonScience/massive", data_files={"train": "en-US/train/0000.parquet"},
               revision="refs/convert/parquet", split="train")
    names = _load("SetFit/amazon_massive_intent_en-US", split="train")
    id2label = {r["id"]: r["label_text"] for r in names}
    rows = []
    for r in ds:
        lab = id2label.get(r["id"])
        if lab not in MASSIVE_KEEP:
            continue
        text, spans = _parse_massive_annot(r["annot_utt"])
        rows.append({"text": text, "source": "massive", "original_label": lab, "original_slots": spans})
    return rows


def load_multiwoz(limit, rng):
    ds = _load("pfb30/multi_woz_v22", revision="refs/convert/parquet", split="train")
    rows = []
    for d in ds:
        if not MWOZ_SERVICES & set(d["services"]):
            continue
        t = d["turns"]
        for spk, utt, fr in zip(t["speaker"], t["utterance"], t["frames"]):
            if spk != 0:
                continue
            spans, label = [], None
            for svc, st, sl in zip(fr["service"], fr["state"], fr["slots"]):
                if st.get("active_intent") not in (None, "NONE") and svc in MWOZ_SERVICES:
                    label = st["active_intent"]
                for s, v, a, b in zip(sl["slot"], sl["value"], sl["start"], sl["exclusive_end"]):
                    if a is not None and b is not None and 0 <= a < b <= len(utt):
                        spans.append({"slot": s, "text": utt[a:b], "start": a, "end": b})
            if label:
                rows.append({"text": utt, "source": "multiwoz22", "original_label": label,
                             "original_slots": spans})
    return rows


def load_sgd(limit, rng):
    ds = _load("google-research-datasets/schema_guided_dstc8",
               data_files={"train": "dialogues/train/0000.parquet"},
               revision="refs/convert/parquet", split="train")
    rows = []
    for d in ds:
        if not any(s.startswith(SGD_SERVICE_PREFIX) for s in d["services"]):
            continue
        t = d["turns"]
        for spk, utt, fr in zip(t["speaker"], t["utterance"], t["frames"]):
            if spk != 0:
                continue
            spans, label = [], None
            for svc, sl, st in zip(fr["service"], fr["slots"], fr["state"]):
                if not svc.startswith(SGD_SERVICE_PREFIX):
                    continue
                label = (st or {}).get("active_intent") or label
                for s, a, b in zip(sl["slot"], sl["start"], sl["exclusive_end"]):
                    spans.append({"slot": s, "text": utt[a:b], "start": a, "end": b})
            if label:
                rows.append({"text": utt, "source": "sgd", "original_label": label,
                             "original_slots": spans})
    return rows


def load_tweet_eval(limit, rng):
    ds = _load("cardiffnlp/tweet_eval", name="sentiment", split="train")
    lab = {0: "negative", 1: "neutral", 2: "positive"}
    return [{"text": r["text"], "source": "tweet_eval", "original_label": lab[r["label"]],
             "original_slots": []} for r in ds]


LOADERS = {"clinc150": load_clinc, "massive": load_massive, "multiwoz22": load_multiwoz,
           "sgd": load_sgd, "tweet_eval": load_tweet_eval}


def build(cfg) -> dict:
    global HF_CACHE
    HF_CACHE = str(path(cfg, "raw", "hf_cache"))
    limit = cfg["public_seeds"]["max_per_source"]
    out, status = [], {}
    for name, fn in LOADERS.items():
        rng = rng_for(cfg["seed"], "seeds", name)
        try:
            rows = fn(limit, rng)
            seen, uniq = set(), []
            for r in rows:
                k = r["text"].strip().lower()
                if k and k not in seen:
                    seen.add(k)
                    uniq.append(r)
            rng.shuffle(uniq)
            uniq = uniq[:limit]
            for i, r in enumerate(uniq):
                r["id"] = f"{name}-{i:05d}"
            out.extend(uniq)
            status[name] = {"ok": True, "loaded": len(rows), "kept": len(uniq)}
            log(f"[seeds] {name}: loaded {len(rows)} kept {len(uniq)}")
        except Exception as e:  # never block on public data
            status[name] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            log(f"[seeds] {name}: FAILED ({type(e).__name__}) - skipped")
    write_jsonl(path(cfg, "raw", "public_seeds.jsonl"), out)
    with open(path(cfg, "raw", "public_seeds_status.json"), "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
    return status
