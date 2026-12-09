"""Splits and exports: master.jsonl -> intent / sentiment / NER / NBA files + review/gold templates."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict

from sklearn.model_selection import train_test_split

from .common import (NBA_CSV_COLUMNS, NBA_CSV_EXTRA, log, norm_text, path, rng_for, word_tokens,
                     write_jsonl)
from .validate import ValidationError, check_splits

SPLITS = ["train", "val", "test"]


# ----------------------------------------------------------------------------- BIO
def to_bio(text: str, entities: list[dict]) -> tuple[list[str], list[str], list[list[int]]]:
    toks = word_tokens(text)
    tags = ["O"] * len(toks)
    for e in entities:
        first = True
        for i, (_, s, t) in enumerate(toks):
            if s >= e["start"] and t <= e["end"]:
                tags[i] = ("B-" if first else "I-") + e["slot"]
                first = False
            elif s < e["end"] and t > e["start"]:
                raise ValueError(f"entity not token-aligned: {text!r} {e}")
    return [w for w, _, _ in toks], tags, [[s, t] for _, s, t in toks]


def decode_bio(tags: list[str], offsets: list[list[int]]) -> list[dict]:
    spans, cur = [], None
    for tag, (s, t) in zip(tags, offsets):
        if tag.startswith("B-") or (tag.startswith("I-") and (cur is None or cur["slot"] != tag[2:])):
            if cur:
                spans.append(cur)
            cur = {"slot": tag[2:], "start": s, "end": t}
        elif tag.startswith("I-"):
            cur["end"] = t
        else:
            if cur:
                spans.append(cur)
            cur = None
    if cur:
        spans.append(cur)
    return spans


# ----------------------------------------------------------------------------- splits
def split_conversations(conv_rows: list[dict], cfg: dict) -> dict:
    ids = sorted({r["conv_id"] for r in conv_rows})
    rng = rng_for(cfg["seed"], "split")
    rng.shuffle(ids)
    n = len(ids)
    a = int(round(n * cfg["split"]["train"]))
    b = a + int(round(n * cfg["split"]["val"]))
    return {"train": sorted(ids[:a]), "val": sorted(ids[a:b]), "test": sorted(ids[b:])}


def split_single(single: list[dict], conv_texts: set, cfg: dict) -> tuple[dict, dict]:
    seen, uniq, dropped = set(), [], Counter()
    for m in single:
        k = norm_text(m["text"])
        if k in conv_texts:
            dropped["in_conversations"] += 1
            continue
        if k in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(k)
        uniq.append(m)
    ids = [m["msg_id"] for m in uniq]
    y = [m["intent"] for m in uniq]
    sp = cfg["split"]
    try:
        tr, rest, _, yrest = train_test_split(ids, y, train_size=sp["train"], stratify=y, random_state=cfg["seed"])
        va, te = train_test_split(rest, train_size=sp["val"] / (sp["val"] + sp["test"]), stratify=yrest,
                                  random_state=cfg["seed"])
    except ValueError:  # a class too small to stratify (tiny smoke runs)
        tr, rest = train_test_split(ids, train_size=sp["train"], random_state=cfg["seed"])
        va, te = train_test_split(rest, train_size=0.5, random_state=cfg["seed"])
    return {"train": sorted(tr), "val": sorted(va), "test": sorted(te)}, dict(dropped)


# ----------------------------------------------------------------------------- writers
def _csv(p, header, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def nba_row(r: dict) -> list:
    s = r["state_after"]
    vals = {
        "customer_message": r["text"], "intent": r["intent"], "sentiment": r["sentiment"],
        "travel_motivation": s["travel_motivation"], "travel_type": s["travel_type"],
        "destination": s["destination"], "budget": s["budget"], "travel_dates": s["travel_dates"],
        "duration": s["duration"], "preferred_activities": s["preferred_activities"],
        "accommodation_preference": s["accommodation_preference"],
        "missing_information": "|".join(r["missing_information"]) or "NONE",
        "conversation_stage": r["conversation_stage"], "previous_action": r["previous_action"],
        "next_best_action": r["next_best_action"],
        "acceptable_actions": "|".join(r["acceptable_actions"]), "conv_id": r["conv_id"], "turn": r["turn"],
    }
    return [vals[c] for c in NBA_CSV_COLUMNS + NBA_CSV_EXTRA]


def review_sample(conv_rows, single, cfg) -> list[dict]:
    n = cfg["report"]["review_sample_size"]
    rng = rng_for(cfg["seed"], "review")
    groups = defaultdict(list)
    for r in conv_rows:
        groups[(r["intent"], r["next_best_action"], r["source"])].append(("conv", r))
    for r in single:
        groups[(r["intent"], "", r["source"])].append(("single", r))
    keys = sorted(groups)
    for k in keys:
        rng.shuffle(groups[k])
    out, i = [], 0
    while len(out) < n and any(groups[k] for k in keys):
        k = keys[i % len(keys)]
        if groups[k]:
            kind, r = groups[k].pop()
            out.append({"id": f"{r['conv_id']}#{r['turn']}" if kind == "conv" else r["msg_id"],
                        "kind": kind, "text": r["text"], "intent": r["intent"], "sentiment": r["sentiment"],
                        "entities": json.dumps([[e["slot"], e["text"]] for e in r["entities"]], ensure_ascii=False),
                        "conversation_stage": r.get("conversation_stage", ""),
                        "previous_action": r.get("previous_action", ""),
                        "next_best_action": r.get("next_best_action", ""),
                        "acceptable_actions": "|".join(r.get("acceptable_actions", [])),
                        "source": r["source"], "correct_intent": "", "correct_sentiment": "",
                        "correct_nba": "", "notes": ""})
        i += 1
    return out


def export_all(conv_rows: list[dict], single: list[dict], cfg: dict) -> dict:
    out_dir = path(cfg, "processed")
    conv_split = split_conversations(conv_rows, cfg)
    cid2sp = {c: sp for sp, ids in conv_split.items() for c in ids}
    conv_texts = {norm_text(r["text"]) for r in conv_rows}
    single_split, dropped_single = split_single(single, conv_texts, cfg)
    mid2sp = {m: sp for sp, ids in single_split.items() for m in ids}

    for r in conv_rows:
        r["split"] = cid2sp[r["conv_id"]]
    write_jsonl(out_dir / "master.jsonl", conv_rows)
    for sp in SPLITS:
        write_jsonl(out_dir / f"master_{sp}.jsonl", [r for r in conv_rows if r["split"] == sp])
    kept_single = [dict(m, split=mid2sp[m["msg_id"]]) for m in single if m["msg_id"] in mid2sp]
    write_jsonl(out_dir / "single_messages.jsonl", kept_single)

    # text-level pool: conversation turns (split by conversation) + single messages
    pool = [(r["split"], r, r.get("ner_ok", True)) for r in conv_rows] + \
           [(m["split"], m, m.get("ner_ok", True)) for m in kept_single]
    order = {"train": 0, "val": 1, "test": 2}
    pool.sort(key=lambda x: order[x[0]])  # a text seen in train is never kept in val/test
    owner, text_rows, leak_drop, dup_drop = {}, defaultdict(list), Counter(), Counter()
    for sp, r, ner_ok in pool:
        k = norm_text(r["text"])
        if k in owner:
            (leak_drop if owner[k] != sp else dup_drop)[sp] += 1
            continue
        owner[k] = sp
        text_rows[sp].append((r, ner_ok))

    exports = {"intent": {}, "sentiment": {}, "ner": {}}
    for sp in SPLITS:
        rows = text_rows[sp]
        _csv(out_dir / f"intent_{sp}.csv", ["text", "label"], [[r["text"], r["intent"]] for r, _ in rows])
        _csv(out_dir / f"sentiment_{sp}.csv", ["text", "label"], [[r["text"], r["sentiment"]] for r, _ in rows])
        ner = []
        for r, ok in rows:
            if not ok:
                continue
            toks, tags, offs = to_bio(r["text"], r["entities"])
            ner.append({"id": r.get("msg_id") or f"{r['conv_id']}#{r['turn']}", "text": r["text"], "tokens": toks,
                        "ner_tags": tags, "token_offsets": offs,
                        "entities": [{k: e[k] for k in ("slot", "text", "start", "end", "value")}
                                     for e in r["entities"]]})
        write_jsonl(out_dir / f"ner_{sp}.jsonl", ner)
        _csv(out_dir / f"nba_{sp}.csv", NBA_CSV_COLUMNS + NBA_CSV_EXTRA,
             [nba_row(r) for r in conv_rows if r["split"] == sp])
        exports["intent"][sp] = [r["text"] for r, _ in rows]
        exports["ner"][sp] = [x["text"] for x in ner]

    _csv(out_dir / "gold_template_nba.csv", NBA_CSV_COLUMNS + ["acceptable_actions", "notes"], [])
    _csv(out_dir / "gold_template_messages.csv",
         ["text", "intent", "sentiment", "entities_json", "travel_type", "travel_motivation", "notes"], [])
    rs = review_sample(conv_rows, kept_single, cfg)
    _csv(path(cfg, "review", "review_sample.csv"), list(rs[0].keys()) if rs else ["id"],
         [list(r.values()) for r in rs])

    splits = {"conversations": conv_split, "single_messages": single_split,
              "single_dropped_before_split": dropped_single,
              "text_level_dropped_cross_split": dict(leak_drop),
              "text_level_dropped_within_split_duplicates": dict(dup_drop),
              "text_level_counts": {sp: len(text_rows[sp]) for sp in SPLITS}}
    leak_errs = check_splits(splits, {"intent": exports["intent"], "ner": exports["ner"]})
    with open(out_dir / "splits.json", "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=1)
    if leak_errs:
        raise ValidationError("split leakage:\n" + "\n".join(leak_errs[:20]))
    conv_text_overlap = 0
    by_sp = defaultdict(set)
    for r in conv_rows:
        by_sp[r["split"]].add(norm_text(r["text"]))
    conv_text_overlap = len((by_sp["val"] | by_sp["test"]) & by_sp["train"])
    splits["nba_text_overlap_with_train"] = conv_text_overlap
    log(f"[export] conv splits {[len(conv_split[s]) for s in SPLITS]}, text-level rows "
        f"{[len(text_rows[s]) for s in SPLITS]}, review sample {len(rs)}")
    return splits
