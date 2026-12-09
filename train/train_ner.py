"""Fine-tune a transformer for slot NER (token classification, BIO) - Colab GPU recommended.

Data : data/processed/ner_{train,val,test}.jsonl (word tokens, ner_tags, token_offsets)
       + gold set data/processed/gold_template_messages.csv (column entities_json) if filled
Out  : results/ner/metrics.json (span-level precision/recall/F1 per slot, exact match), models/ner/

Labels go on the first sub-token of each word (others -100); predictions are read back per word
and decoded to character spans with src.export.decode_bio.

Usage:
  python train/train_ner.py
  python train/train_ner.py --model distilbert-base-uncased --limit 300 --epochs 1   # smoke test
"""
import argparse
import json
import time
from collections import Counter

from utils import (MODELS, PROCESSED, device, env_info, gold_entities, gold_messages, save_results,
                   set_seed, word_tokens)

from src.common import SPAN_SLOTS, read_jsonl  # noqa: E402
from src.export import decode_bio, to_bio  # noqa: E402

LABELS = ["O"] + [f"{p}-{s}" for s in SPAN_SLOTS for p in ("B", "I")]
L2I = {l: i for i, l in enumerate(LABELS)}


def span_scores(gold_spans: list[list[tuple]], pred_spans: list[list[tuple]]) -> dict:
    """Exact-match span P/R/F1 per slot and micro overall. Spans are (slot, start, end)."""
    tp, fp, fn = Counter(), Counter(), Counter()
    for g, p in zip(gold_spans, pred_spans):
        gs, ps = set(g), set(p)
        for s in ps & gs:
            tp[s[0]] += 1
        for s in ps - gs:
            fp[s[0]] += 1
        for s in gs - ps:
            fn[s[0]] += 1

    def prf(t, f_p, f_n):
        p = t / (t + f_p) if t + f_p else 0.0
        r = t / (t + f_n) if t + f_n else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "support": t + f_n}

    per = {s: prf(tp[s], fp[s], fn[s]) for s in SPAN_SLOTS}
    micro = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    macro_f1 = round(sum(per[s]["f1"] for s in SPAN_SLOTS if per[s]["support"]) /
                     max(1, sum(1 for s in SPAN_SLOTS if per[s]["support"])), 4)
    return {"n": len(gold_spans), "micro": micro, "macro_f1": macro_f1, "per_slot": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    set_seed(a.seed)

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    data = {s: read_jsonl(PROCESSED / f"ner_{s}.jsonl") for s in ("train", "val", "test")}
    if a.limit:
        data = {s: v[: (a.limit if s == "train" else max(50, a.limit // 4))] for s, v in data.items()}
    gold = []
    for r in gold_messages():
        ents = gold_entities(r["text"], r.get("entities_json", ""))
        try:
            toks, tags, offs = to_bio(r["text"], ents)
        except ValueError as e:
            print("[gold] skipped (entity not word-aligned):", e)
            continue
        gold.append({"text": r["text"], "tokens": toks, "ner_tags": tags, "token_offsets": offs})
    print({s: len(v) for s, v in data.items()}, "gold:", len(gold))

    dev = device()
    kw = {"add_prefix_space": True} if "roberta" in a.model.lower() else {}
    tok = AutoTokenizer.from_pretrained(a.model, **kw)
    model = AutoModelForTokenClassification.from_pretrained(
        a.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I).to(dev)

    def encode(rows, with_labels=True):
        enc = tok([r["tokens"] for r in rows], is_split_into_words=True, truncation=True, max_length=a.max_len)
        out = []
        for i, r in enumerate(rows):
            wids = enc.word_ids(i)
            item = {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "word_ids": wids}
            if with_labels:
                prev, lab = None, []
                for w in wids:
                    lab.append(-100 if w is None or w == prev else L2I[r["ner_tags"][w]])
                    prev = w
                item["labels"] = lab
            out.append(item)
        return out

    def collate(batch):
        labs = [b["labels"] for b in batch]
        feats = [{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch]
        out = tok.pad(feats, return_tensors="pt")
        L = out["input_ids"].shape[1]
        out["labels"] = torch.tensor([l + [-100] * (L - len(l)) for l in labs])
        return out

    @torch.no_grad()
    def predict_spans(rows):
        model.eval()
        res = []
        for i in range(0, len(rows), 64):
            chunk = rows[i:i + 64]
            enc_items = encode(chunk, with_labels=False)
            feats = [{"input_ids": e["input_ids"], "attention_mask": e["attention_mask"]} for e in enc_items]
            batch = tok.pad(feats, return_tensors="pt").to(dev)
            pred = model(**batch).logits.argmax(-1).cpu().tolist()
            for r, e, p in zip(chunk, enc_items, pred):
                tags, prev = ["O"] * len(r["tokens"]), None
                for j, w in enumerate(e["word_ids"]):
                    if w is not None and w != prev:
                        tags[w] = LABELS[p[j]]
                    prev = w
                res.append([(s["slot"], s["start"], s["end"]) for s in decode_bio(tags, r["token_offsets"])])
        return res

    def gold_spans(rows):
        return [[(s["slot"], s["start"], s["end"]) for s in decode_bio(r["ner_tags"], r["token_offsets"])]
                for r in rows]

    train_ds = encode(data["train"])
    g = torch.Generator().manual_seed(a.seed)
    dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, collate_fn=collate, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = len(dl) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best, best_state, hist = -1.0, None, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for batch in dl:
            batch = {k: v.to(dev) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot += loss.item()
        vm = span_scores(gold_spans(data["val"]), predict_spans(data["val"]))
        hist.append({"epoch": ep, "train_loss": round(tot / len(dl), 4), "val_micro_f1": vm["micro"]["f1"]})
        print(hist[-1])
        if vm["micro"]["f1"] > best:
            best = vm["micro"]["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    res = {"task": "ner", "model": a.model, "args": vars(a), "env": env_info(), "labels": LABELS,
           "train_rows": len(data["train"]), "train_seconds": round(time.time() - t0, 1),
           "val_history": hist, "eval": {}}
    for split, rows in (("val", data["val"]), ("test", data["test"]), ("gold", gold)):
        if not rows:
            res["eval"][split] = "not available (gold set empty)" if split == "gold" else "empty"
            continue
        res["eval"][split] = span_scores(gold_spans(rows), predict_spans(rows))
    out = save_results("ner", res)
    if not a.no_save:
        model.save_pretrained(MODELS / "ner")
        tok.save_pretrained(MODELS / "ner")
    print(json.dumps({k: (v if isinstance(v, str) else {"micro": v["micro"], "macro_f1": v["macro_f1"]})
                      for k, v in res["eval"].items()}, indent=1))
    print("results ->", out)


if __name__ == "__main__":
    main()
