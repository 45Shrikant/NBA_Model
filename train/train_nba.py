"""Next-Best-Action classifier on structured session features (CPU, scikit-learn).

Data : data/processed/nba_{train,val,test}.csv (+ gold_template_nba.csv if filled)
Features (all available at runtime from the NLU models + session memory):
  one-hot: intent, sentiment, travel_motivation, travel_type, conversation_stage, previous_action
  known/unknown flag per slot, multi-hot missing_information, turn number,
  optional TF-IDF of the customer message (--text)
Models: majority baseline, logistic regression, random forest, histogram gradient boosting.
The model with the best val *acceptable accuracy* is kept.

Metrics:
  accuracy / macro-F1  vs the sampled playbook label (upper bound < 100% because ask turns sample
                       among several valid asks)
  top-2 accuracy       label in the 2 most probable actions
  acceptable accuracy  prediction is one of acceptable_actions (the main metric)
Note: evaluation uses the dataset's (gold) intent/sentiment, i.e. assumes perfect NLU.

Out: results/nba/metrics.json, classification_report.txt, confusion_test.csv, models/nba/model.joblib

Usage: python train/train_nba.py [--text]
"""
import argparse
import json
import time

import numpy as np
from utils import (MODELS, PROCESSED, RESULTS, classification_metrics, confusion_csv, env_info, read_csv,
                   save_results, set_seed)

from src.common import MISSING_VOCAB, NBA_ACTIONS, SPAN_SLOTS, UNKNOWN  # noqa: E402

CATS = ["intent", "sentiment", "travel_motivation", "travel_type", "conversation_stage", "previous_action"]


def featurize_rows(rows):
    feats = []
    for r in rows:
        d = {f"{c}={r[c]}": 1 for c in CATS}
        for s in SPAN_SLOTS:
            d[f"known:{s}"] = int(str(r[s]).strip() not in ("", UNKNOWN, "NONE"))
        miss = set(filter(None, r["missing_information"].split("|")))
        for m in MISSING_VOCAB:
            d[f"missing:{m}"] = int(m in miss)
        d["turn"] = min(int(r.get("turn") or 1), 10) / 10
        feats.append(d)
    return feats


def acceptable_acc(rows, pred):
    ok = [p in set(r["acceptable_actions"].split("|")) for r, p in zip(rows, pred) if r.get("acceptable_actions")]
    return round(float(np.mean(ok)), 4) if ok else None


def top2_acc(rows, proba, classes):
    if proba is None:
        return None
    top2 = np.argsort(-proba, axis=1)[:, :2]
    return round(float(np.mean([r["next_best_action"] in {classes[i] for i in t}
                                for r, t in zip(rows, top2)])), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true", help="add TF-IDF features of the customer message")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    set_seed(a.seed)
    from scipy.sparse import hstack
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    import joblib

    data = {s: read_csv(PROCESSED / f"nba_{s}.csv") for s in ("train", "val", "test")}
    gold = [r for r in read_csv(PROCESSED / "gold_template_nba.csv") if r.get("next_best_action", "").strip()]
    for r in gold:
        r.setdefault("turn", "1")
    print({s: len(v) for s, v in data.items()}, "gold:", len(gold))

    dv = DictVectorizer()
    dv.fit(featurize_rows(data["train"]))
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True) if a.text else None
    if tf:
        tf.fit([r["customer_message"] for r in data["train"]])

    def X(rows):
        m = dv.transform(featurize_rows(rows))
        return hstack([m, tf.transform([r["customer_message"] for r in rows])]).tocsr() if tf else m.tocsr()

    Xs = {s: X(v) for s, v in data.items()}
    ys = {s: [r["next_best_action"] for r in v] for s, v in data.items()}
    candidates = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=3000, C=2.0),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=a.seed, n_jobs=-1),
        "hist_gbdt": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=a.seed),
    }
    t0 = time.time()
    summary, fitted = {}, {}
    for name, clf in candidates.items():
        dense = name == "hist_gbdt"
        clf.fit(Xs["train"].toarray() if dense else Xs["train"], ys["train"])
        fitted[name] = clf
        row = {}
        for s in ("val", "test"):
            xx = Xs[s].toarray() if dense else Xs[s]
            pred = list(clf.predict(xx))
            proba = clf.predict_proba(xx) if hasattr(clf, "predict_proba") else None
            m = classification_metrics(ys[s], pred, NBA_ACTIONS)
            row[s] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                      "top2_accuracy": top2_acc(data[s], proba, list(clf.classes_)),
                      "acceptable_accuracy": acceptable_acc(data[s], pred)}
        summary[name] = row
        print(name, json.dumps(row))
    best = max((n for n in candidates if n != "majority_baseline"),
               key=lambda n: (summary[n]["val"]["acceptable_accuracy"], summary[n]["val"]["macro_f1"]))
    clf = fitted[best]
    dense = best == "hist_gbdt"

    res = {"task": "nba", "best_model": best, "features": "structured" + (" + tfidf(text)" if tf else ""),
           "args": vars(a), "env": env_info(), "train_rows": len(data["train"]),
           "train_seconds": round(time.time() - t0, 1), "model_comparison": summary, "eval": {},
           "note": "intent/sentiment inputs are dataset labels (perfect-NLU assumption)"}
    for s, rows in (("val", data["val"]), ("test", data["test"]), ("gold", gold)):
        if not rows:
            res["eval"][s] = "not available (gold set empty)"
            continue
        xx = X(rows)
        xx = xx.toarray() if dense else xx
        pred = list(clf.predict(xx))
        y = [r["next_best_action"] for r in rows]
        m = classification_metrics(y, pred, NBA_ACTIONS)
        m["top2_accuracy"] = top2_acc(rows, clf.predict_proba(xx), list(clf.classes_))
        m["acceptable_accuracy"] = acceptable_acc(rows, pred)
        res["eval"][s] = m
        if s in ("test", "gold"):
            (RESULTS / "nba").mkdir(parents=True, exist_ok=True)
            confusion_csv(RESULTS / "nba" / f"confusion_{s}.csv", y, pred, NBA_ACTIONS)
    out = save_results("nba", res)
    (MODELS / "nba").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "dict_vectorizer": dv, "tfidf": tf, "dense": dense}, MODELS / "nba" / "model.joblib")
    print("best:", best)
    print(json.dumps({k: (v if isinstance(v, str) else {m: v[m] for m in
                                                         ("n", "accuracy", "macro_f1", "top2_accuracy",
                                                          "acceptable_accuracy")})
                      for k, v in res["eval"].items()}, indent=1))
    print("results ->", out)


if __name__ == "__main__":
    main()
