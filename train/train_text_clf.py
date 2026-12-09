"""Fine-tune a transformer for INTENT or SENTIMENT classification (Colab GPU recommended).

Data : data/processed/{task}_{train,val,test}.csv  (text,label)
       + gold set data/processed/gold_template_messages.csv if filled
Out  : results/{task}/metrics.json, classification_report.txt, confusion_test.csv, val_history.json
       models/{task}/ (best checkpoint by val macro-F1; tokenizer + label maps)

Plain PyTorch loop (no Trainer/accelerate dependency). Class-weighted cross-entropy.

Usage:
  python train/train_text_clf.py --task intent
  python train/train_text_clf.py --task sentiment --epochs 4
  python train/train_text_clf.py --task intent --model distilbert-base-uncased
  python train/train_text_clf.py --task intent --model distilbert-base-uncased --limit 300 --epochs 1   # smoke test
"""
import argparse
import json
import time

from utils import (MODELS, PROCESSED, classification_metrics, confusion_csv, device, env_info,
                   gold_messages, read_csv, save_results, set_seed)

from src.common import INTENTS, SENTIMENTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["intent", "sentiment"], required=True)
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="limit train rows (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    set_seed(a.seed)

    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    labels = INTENTS if a.task == "intent" else SENTIMENTS
    l2i = {l: i for i, l in enumerate(labels)}
    data = {s: read_csv(PROCESSED / f"{a.task}_{s}.csv") for s in ("train", "val", "test")}
    if a.limit:
        data["train"] = data["train"][: a.limit]
        data["val"] = data["val"][: max(50, a.limit // 4)]
        data["test"] = data["test"][: max(50, a.limit // 4)]
    gold = [{"text": r["text"], "label": r[a.task].strip().upper()} for r in gold_messages()
            if r.get(a.task, "").strip().upper() in l2i]
    print({s: len(v) for s, v in data.items()}, "gold:", len(gold))

    dev = device()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i).to(dev)

    def encode(rows):
        enc = tok([r["text"] for r in rows], truncation=True, max_length=a.max_len)
        return [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
                 "labels": l2i[r["label"]]} for i, r in enumerate(rows)]

    def collate(batch):
        # do not mutate the dataset items (they are reused every epoch)
        lab = torch.tensor([b["labels"] for b in batch])
        out = tok.pad([{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch],
                      return_tensors="pt")
        out["labels"] = lab
        return out

    train_ds = encode(data["train"])
    counts = np.bincount([x["labels"] for x in train_ds], minlength=len(labels)).astype(float)
    weights = torch.tensor(np.where(counts > 0, (counts.sum() / np.maximum(counts, 1)) ** 0.5, 0.0),
                           dtype=torch.float)
    weights = (weights / weights[weights > 0].mean()).to(dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    g = torch.Generator().manual_seed(a.seed)
    dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, collate_fn=collate, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = len(dl) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    @torch.no_grad()
    def predict(rows):
        model.eval()
        preds = []
        for i in range(0, len(rows), 128):
            batch = rows[i:i + 128]
            enc = tok([r["text"] for r in batch], truncation=True, max_length=a.max_len, padding=True,
                      return_tensors="pt").to(dev)
            preds += model(**enc).logits.argmax(-1).tolist()
        return [labels[p] for p in preds]

    best, best_state, hist = -1.0, None, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for batch in dl:
            batch = {k: v.to(dev) for k, v in batch.items()}
            y = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            tot += loss.item()
        vm = classification_metrics([r["label"] for r in data["val"]], predict(data["val"]), labels)
        hist.append({"epoch": ep, "train_loss": round(tot / len(dl), 4), "val_accuracy": vm["accuracy"],
                     "val_macro_f1": vm["macro_f1"]})
        print(hist[-1])
        if vm["macro_f1"] > best:
            best = vm["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    res = {"task": a.task, "model": a.model, "args": vars(a), "env": env_info(),
           "train_rows": len(data["train"]), "train_seconds": round(time.time() - t0, 1),
           "val_history": hist, "eval": {}}
    for split, rows in (("val", data["val"]), ("test", data["test"]), ("gold", gold)):
        if not rows:
            res["eval"][split] = "not available (gold set empty)" if split == "gold" else "empty"
            continue
        pred = predict(rows)
        y = [r["label"] for r in rows]
        res["eval"][split] = classification_metrics(y, pred, labels)
        if split in ("test", "gold"):
            from utils import RESULTS
            (RESULTS / a.task).mkdir(parents=True, exist_ok=True)
            confusion_csv(RESULTS / a.task / f"confusion_{split}.csv", y, pred, labels)
            if split == "test":
                errs = [{"text": r["text"], "true": t, "pred": p} for r, t, p in zip(rows, y, pred) if t != p]
                with open(RESULTS / a.task / "test_errors.json", "w", encoding="utf-8") as f:
                    json.dump(errs[:300], f, indent=1, ensure_ascii=False)
    out = save_results(a.task, res)
    if not a.no_save:
        md = MODELS / a.task
        model.save_pretrained(md)
        tok.save_pretrained(md)
    print(json.dumps({k: (v if isinstance(v, str) else {m: v[m] for m in ("n", "accuracy", "macro_f1")})
                      for k, v in res["eval"].items()}, indent=1))
    print("results ->", out)


if __name__ == "__main__":
    main()
