"""Zero-shot intent weak labels for public seeds and mined templates (run on Colab GPU).

Model: primary MoritzLaurer/deberta-v3-base-zeroshot-v2.0 (config gpu.zeroshot_model);
fallback facebook/bart-large-mnli (config gpu.zeroshot_fallback) if the primary fails to load.

Inputs : data/raw/public_seeds.jsonl (tweet_eval rows skipped), data/interim/mined_templates.jsonl
Outputs: data/interim/weak_labels.jsonl  {id, kind, text, label, score, margin, second, kept, model}
         data/review/low_conf_intent.csv (items below threshold; discarded, never forced)
Resumable: ids already present in weak_labels.jsonl are skipped.

Usage: python gpu/weak_label_intent.py [--limit 200] [--batch-size 32]
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.common import INTENTS, load_config, path, read_jsonl  # noqa: E402

DESCRIPTIONS = {
    "GREETING": "a greeting or hello",
    "TRIP_PLANNING": "planning a trip or holiday in general",
    "DESTINATION_SEARCH": "asking where to travel or choosing a destination",
    "PACKAGE_SEARCH": "looking for holiday or tour packages",
    "BUDGET_ENQUIRY": "the price, cost or budget of a trip",
    "DATE_ENQUIRY": "travel dates, timing, season or trip duration",
    "ACTIVITY_ENQUIRY": "activities, attractions or things to do",
    "ACCOMMODATION_ENQUIRY": "hotels, rooms or places to stay",
    "BOOKING_ENQUIRY": "booking or reserving a trip, or asking for a quotation",
    "PACKAGE_OBJECTION": "complaining that an offer is too expensive or unsuitable",
    "INFORMATION_REQUEST": "practical travel information such as visas, weather, luggage, inclusions or policies",
    "HUMAN_ASSISTANCE": "asking to talk to a human agent or get a call back",
}
TEMPLATE = "This message is about {}."


def load_pipe(cfg):
    from transformers import pipeline
    dev = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    for name in (cfg["gpu"]["zeroshot_model"], cfg["gpu"]["zeroshot_fallback"]):
        try:
            p = pipeline("zero-shot-classification", model=name, device=dev, torch_dtype=dtype)
            print(f"loaded {name} on {'cuda' if dev == 0 else 'cpu'}")
            return p, name
        except Exception as e:  # fallback
            print(f"could not load {name}: {type(e).__name__}: {str(e)[:200]}")
    raise SystemExit("no zero-shot model could be loaded")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config()
    bs = a.batch_size or cfg["gpu"]["batch_size"]
    items = [{"id": r["id"], "kind": "seed", "text": r["text"]}
             for r in read_jsonl(path(cfg, "raw", "public_seeds.jsonl")) if r["source"] != "tweet_eval"]
    items += [{"id": "tpl:" + r["id"], "kind": "mined", "text": r["template"].replace("{", "").replace("}", "")}
              for r in read_jsonl(path(cfg, "interim", "mined_templates.jsonl"))]
    out_p = path(cfg, "interim", "weak_labels.jsonl")
    done = {r["id"] for r in read_jsonl(out_p)}
    todo = [it for it in items if it["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(items)} items, {len(done)} already done, processing {len(todo)}")
    if not todo:
        return
    pipe, model_name = load_pipe(cfg)
    labels = [DESCRIPTIONS[i] for i in INTENTS]
    back = {DESCRIPTIONS[i]: i for i in INTENTS}
    thr, mthr = cfg["gpu"]["zeroshot_min_score"], cfg["gpu"]["zeroshot_min_margin"]
    low = []
    with open(out_p, "a", encoding="utf-8") as f, torch.no_grad():
        for s in tqdm(range(0, len(todo), bs)):
            batch = todo[s:s + bs]
            res = pipe([b["text"] for b in batch], candidate_labels=labels, hypothesis_template=TEMPLATE,
                       multi_label=False, batch_size=bs)
            if isinstance(res, dict):
                res = [res]
            for b, r in zip(batch, res):
                top, second = r["labels"][0], r["labels"][1]
                score, margin = r["scores"][0], r["scores"][0] - r["scores"][1]
                kept = score >= thr and margin >= mthr
                row = {**b, "label": back[top], "score": round(float(score), 4),
                       "margin": round(float(margin), 4), "second": back[second], "kept": kept,
                       "model": model_name}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if not kept:
                    low.append(row)
            f.flush()
    rp = path(cfg, "review", "low_conf_intent.csv")
    new = not rp.exists()
    with open(rp, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "kind", "text", "label", "score", "margin", "second", "correct_intent"])
        if new:
            w.writeheader()
        for r in low:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print(f"done: {len(todo) - len(low)} kept, {len(low)} low-confidence -> {rp}")


if __name__ == "__main__":
    main()
