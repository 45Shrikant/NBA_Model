"""Shared helpers for training/evaluation scripts."""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.common import load_config, word_tokens  # noqa: E402,F401

PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_csv(p) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)]


def classification_metrics(y_true, y_pred, labels) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    present = [l for l in labels if l in set(y_true) | set(y_pred)]
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4) if y_true else None,
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4)
        if y_true else None,
        "report": classification_report(y_true, y_pred, labels=present, zero_division=0, digits=3,
                                        output_dict=False) if y_true else "",
    }


def confusion_csv(path, y_true, y_pred, labels) -> None:
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + labels)
        for lab, row in zip(labels, cm):
            w.writerow([lab] + list(row))


def save_results(task: str, results: dict) -> Path:
    out = RESULTS / task
    out.mkdir(parents=True, exist_ok=True)
    reports = {}
    for split, m in results.get("eval", {}).items():
        if isinstance(m, dict) and "report" in m:
            reports[split] = m.pop("report")
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(out / "classification_report.txt", "w", encoding="utf-8") as f:
        for split, rep in reports.items():
            f.write(f"===== {split} =====\n{rep}\n")
    return out


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def gold_messages() -> list[dict]:
    """Rows of the hand-written gold message set (empty list until it is filled)."""
    rows = read_csv(PROCESSED / "gold_template_messages.csv")
    return [r for r in rows if r.get("text", "").strip()]


def gold_entities(text: str, entities_json: str) -> list[dict]:
    """entities_json is either [["slot","surface"], ...] (offsets located automatically, left to right)
    or [{"slot":..,"start":..,"end":..}, ...]."""
    if not entities_json or not entities_json.strip():
        return []
    raw = json.loads(entities_json)
    out, pos = [], 0
    for e in raw:
        if isinstance(e, dict) and "start" in e:
            out.append({"slot": e["slot"], "start": int(e["start"]), "end": int(e["end"]),
                        "text": text[int(e["start"]):int(e["end"])]})
            continue
        slot, surf = (e[0], e[1]) if isinstance(e, list) else (e["slot"], e["text"])
        i = text.lower().find(surf.lower(), pos)
        if i < 0:
            i = text.lower().find(surf.lower())
        if i < 0:
            print(f"[gold] entity {surf!r} not found in {text!r} - skipped")
            continue
        out.append({"slot": slot, "start": i, "end": i + len(surf), "text": text[i:i + len(surf)]})
        pos = i + len(surf)
    return out


def env_info() -> dict:
    info = {"python": sys.version.split()[0]}
    try:
        import torch
        import transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__,
                    cuda=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:
        pass
    info["host"] = "colab" if "COLAB_RELEASE_TAG" in os.environ else "local"
    return info
