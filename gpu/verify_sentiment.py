"""Sentiment cross-check of GENERATED messages (run on Colab GPU). Never overwrites labels.

Model: cardiffnlp/twitter-roberta-base-sentiment-latest (config gpu.sentiment_model).
Fallback if it fails to load: cardiffnlp/twitter-roberta-base-sentiment (labels LABEL_0/1/2).

Inputs : data/processed/master.jsonl, data/processed/single_messages.jsonl
Outputs: data/interim/sentiment_check.jsonl  {key, text, our_label, model_label, model_score}
         data/review/sentiment_disagreements.csv (our label != model label AND model score >= threshold)
Resumable by message key (normalized text).

Usage: python gpu/verify_sentiment.py [--limit 200]
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.common import load_config, norm_text, path, read_jsonl  # noqa: E402

MAP = {"negative": "NEGATIVE", "neutral": "NEUTRAL", "positive": "POSITIVE",
       "label_0": "NEGATIVE", "label_1": "NEUTRAL", "label_2": "POSITIVE"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config()
    from transformers import pipeline
    rows = read_jsonl(path(cfg, "processed", "master.jsonl")) + read_jsonl(path(cfg, "processed", "single_messages.jsonl"))
    uniq = {}
    for r in rows:
        uniq.setdefault(norm_text(r["text"]), (r["text"], r["sentiment"]))
    out_p = path(cfg, "interim", "sentiment_check.jsonl")
    done = {r["key"] for r in read_jsonl(out_p)}
    todo = [(k, t, s) for k, (t, s) in uniq.items() if k not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(uniq)} unique messages, {len(done)} done, processing {len(todo)}")
    if not todo:
        return
    dev = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = None
    for name in (cfg["gpu"]["sentiment_model"], "cardiffnlp/twitter-roberta-base-sentiment"):
        try:
            pipe = pipeline("sentiment-analysis", model=name, device=dev, torch_dtype=dtype, truncation=True)
            print("loaded", name)
            break
        except Exception as e:
            print(f"could not load {name}: {str(e)[:200]}")
    if pipe is None:
        raise SystemExit("no sentiment model")
    bs = cfg["gpu"]["batch_size"]
    thr = cfg["gpu"]["sentiment_disagree_min_score"]
    dis = []
    with open(out_p, "a", encoding="utf-8") as f, torch.no_grad():
        for s in tqdm(range(0, len(todo), bs)):
            batch = todo[s:s + bs]
            res = pipe([t for _, t, _ in batch], batch_size=bs)
            for (k, t, ours), r in zip(batch, res):
                lab = MAP.get(r["label"].lower(), r["label"].upper())
                row = {"key": k, "text": t, "our_label": ours, "model_label": lab,
                       "model_score": round(float(r["score"]), 4)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if lab != ours and r["score"] >= thr:
                    dis.append(row)
    rp = path(cfg, "review", "sentiment_disagreements.csv")
    new = not rp.exists()
    with open(rp, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["text", "our_label", "model_label", "model_score", "correct_sentiment"])
        if new:
            w.writeheader()
        for r in dis:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print(f"{len(dis)} confident disagreements -> {rp}")


if __name__ == "__main__":
    main()
