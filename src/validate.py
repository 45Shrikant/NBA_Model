"""Automatic dataset checks. `validate_all` raises ValidationError on any hard failure."""
from __future__ import annotations

import zlib
from collections import Counter, defaultdict

import numpy as np

from .common import (ASK_ACTIONS, INTENTS, MISSING_VOCAB, MOTIVATIONS, NBA_ACTIONS, SENTIMENTS,
                     SOURCES, SPAN_SLOTS, STAGES, TRAVEL_TYPES, norm_text)
from .nba_rules import acceptable
from .state import SessionState, extractions_from_message


class ValidationError(Exception):
    pass


def _check_entities(r: dict, where: str, errs: list) -> None:
    for e in r["entities"]:
        if e["slot"] not in SPAN_SLOTS:
            errs.append(f"{where}: unknown slot {e['slot']}")
        if not e["text"].strip():
            errs.append(f"{where}: empty entity text")
        if r["text"][e["start"]:e["end"]] != e["text"]:
            errs.append(f"{where}: offset mismatch {e}")


def _check_labels(r: dict, where: str, errs: list, conv: bool) -> None:
    if r["intent"] not in INTENTS:
        errs.append(f"{where}: unknown intent {r['intent']}")
    if r["sentiment"] not in SENTIMENTS:
        errs.append(f"{where}: unknown sentiment {r['sentiment']}")
    if r["travel_type"] not in TRAVEL_TYPES:
        errs.append(f"{where}: unknown travel_type {r['travel_type']}")
    if r["travel_motivation"] not in MOTIVATIONS:
        errs.append(f"{where}: unknown motivation {r['travel_motivation']}")
    if r["source"] not in SOURCES:
        errs.append(f"{where}: unknown source {r['source']}")
    if "label_conflict_unresolved" in r.get("qa_flags", []):
        errs.append(f"{where}: unresolved label conflict")
    if not conv:
        return
    if r["next_best_action"] not in NBA_ACTIONS:
        errs.append(f"{where}: unknown NBA {r['next_best_action']}")
    if r["conversation_stage"] not in STAGES:
        errs.append(f"{where}: unknown stage {r['conversation_stage']}")
    if r["previous_action"] not in NBA_ACTIONS + ["NONE"]:
        errs.append(f"{where}: unknown previous_action {r['previous_action']}")
    if not set(r["acceptable_actions"]) <= set(NBA_ACTIONS):
        errs.append(f"{where}: unknown acceptable action")
    if not set(r["missing_information"]) <= set(MISSING_VOCAB):
        errs.append(f"{where}: unknown missing-info value")
    if r["speaker"] != "customer":
        errs.append(f"{where}: speaker must be customer")


def replay_conversations(rows: list[dict], cfg: dict, errs: list) -> None:
    """Re-derive state, stage and acceptable actions turn by turn and compare with the rows."""
    convs = defaultdict(list)
    for r in rows:
        convs[r["conv_id"]].append(r)
    for cid, turns in convs.items():
        turns.sort(key=lambda r: r["turn"])
        st = SessionState()
        for k, r in enumerate(turns, start=1):
            w = f"{cid}#{r['turn']}"
            if r["turn"] != k:
                errs.append(f"{w}: turn numbering not consecutive")
            if r["previous_action"] != st.previous_action:
                errs.append(f"{w}: previous_action {r['previous_action']} != replay {st.previous_action}")
            if r["package_shown"] != st.package_shown:
                errs.append(f"{w}: package_shown inconsistent")
            ex = extractions_from_message(r["entities"], r["travel_type"], r["travel_motivation"])
            st.merge(ex)
            st.observe(r["intent"], r["sentiment"])
            if r["state_after"] != st.snapshot():
                errs.append(f"{w}: state_after inconsistent with accumulated entities")
            if r["missing_information"] != st.missing_information():
                errs.append(f"{w}: missing_information inconsistent with state_after")
            if r["conversation_stage"] != st.conversation_stage():
                errs.append(f"{w}: stage {r['conversation_stage']} != rules {st.conversation_stage()}")
            acc, rule, _ = acceptable(st, {"intent": r["intent"], "sentiment": r["sentiment"],
                                           "has_info": bool(ex)}, cfg)
            if acc != r["acceptable_actions"]:
                errs.append(f"{w}: acceptable_actions differ from rules {acc}")
            lab = r["next_best_action"]
            if lab not in r["acceptable_actions"]:
                errs.append(f"{w}: next_best_action not in acceptable_actions")
            if lab == "HUMAN_HANDOFF" and not (r["intent"] == "HUMAN_ASSISTANCE" or st.neg_streak >= 2
                                               or st.objections >= 3):
                errs.append(f"{w}: HUMAN_HANDOFF without trigger")
            if lab == "SEND_QUOTATION" and not r["package_shown"]:
                errs.append(f"{w}: SEND_QUOTATION with package_shown == false")
            if lab in ASK_ACTIONS and st.ask_slot_filled(lab):
                errs.append(f"{w}: repeated ask {lab} of an already-filled slot")
            if lab in ("SEND_QUOTATION", "HUMAN_HANDOFF") and k != len(turns):
                errs.append(f"{w}: conversation continues after terminal action")
            st.apply_action(lab)


def conflicting_duplicates(msgs: list[dict]) -> dict:
    labs = defaultdict(set)
    for m in msgs:
        labs[norm_text(m["text"])].add((m["intent"], m["sentiment"]))
    return {k: v for k, v in labs.items() if len(v) > 1}


def near_duplicate_rate(texts: list[str], cfg: dict, seed: int = 42) -> dict:
    """MinHash-LSH over token sets of unique normalised texts; verified with exact Jaccard."""
    v = cfg["validation"]
    uniq = sorted({norm_text(t) for t in texts})
    sets = [set(t.split()) for t in uniq]
    idx = [i for i, s in enumerate(sets) if len(s) >= v["near_dup_min_tokens"]]
    if not idx:
        return {"checked": 0, "with_near_dup": 0, "rate": 0.0, "unique_texts": len(uniq)}
    n_perm, bands = 32, 8
    rows_per = n_perm // bands
    rs = np.random.RandomState(seed)
    p = (1 << 31) - 1
    a = rs.randint(1, p, n_perm, dtype=np.int64)
    b = rs.randint(0, p, n_perm, dtype=np.int64)
    buckets = defaultdict(list)
    for i in idx:
        h = np.array([zlib.crc32(t.encode()) & 0x7FFFFFFF for t in sets[i]], dtype=np.int64)
        sig = ((np.outer(a, h) + b[:, None]) % p).min(axis=1)
        for bd in range(bands):
            buckets[(bd, tuple(sig[bd * rows_per:(bd + 1) * rows_per]))].append(i)
    has = set()
    thr = v["near_dup_jaccard"]
    for members in buckets.values():
        if len(members) < 2:
            continue
        for x in range(len(members)):
            for y in range(x + 1, min(len(members), x + 50)):
                i, j = members[x], members[y]
                if i in has and j in has:
                    continue
                si, sj = sets[i], sets[j]
                if len(si & sj) / len(si | sj) >= thr:
                    has.update((i, j))
    return {"checked": len(idx), "with_near_dup": len(has), "rate": len(has) / len(idx),
            "unique_texts": len(uniq)}


def validate_all(conv_rows: list[dict], single: list[dict], cfg: dict, raise_on_error: bool = True) -> dict:
    errs: list[str] = []
    for r in conv_rows:
        w = f"{r['conv_id']}#{r['turn']}"
        _check_labels(r, w, errs, conv=True)
        _check_entities(r, w, errs)
    for r in single:
        _check_labels(r, r["msg_id"], errs, conv=False)
        _check_entities(r, r["msg_id"], errs)
    replay_conversations(conv_rows, cfg, errs)
    conf = conflicting_duplicates(conv_rows + single)
    for k, v in list(conf.items())[:20]:
        errs.append(f"duplicate message with conflicting labels: {k!r} -> {sorted(v)}")
    if len(conf) > 20:
        errs.append(f"... {len(conf) - 20} more conflicting duplicates")
    nd = near_duplicate_rate([r["text"] for r in conv_rows + single], cfg, cfg["seed"])
    if nd["rate"] > cfg["validation"]["near_dup_max_rate"]:
        errs.append(f"near-duplicate rate {nd['rate']:.3f} > {cfg['validation']['near_dup_max_rate']}")
    no_slot = sum(1 for r in conv_rows if not r["entities"]) / max(1, len(conv_rows))
    warnings = []
    if no_slot < cfg["validation"]["min_no_slot_share"]:
        warnings.append(f"only {no_slot:.1%} of customer turns have no slot")
    stats = {"errors": len(errs), "conflicting_duplicates": len(conf), "near_dup": nd,
             "no_slot_share": no_slot, "warnings": warnings,
             "qa_flags": dict(Counter(f for r in conv_rows + single for f in r.get("qa_flags", [])))}
    if errs and raise_on_error:
        raise ValidationError(f"{len(errs)} validation errors, first ones:\n" + "\n".join(errs[:25]))
    stats["error_list"] = errs[:50]
    return stats


def check_splits(splits: dict, exports: dict) -> list[str]:
    """No conv_id in more than one split; no normalised text in more than one split of text-level exports."""
    errs = []
    seen = {}
    for sp, ids in splits["conversations"].items():
        for c in ids:
            if c in seen:
                errs.append(f"conv {c} in {seen[c]} and {sp}")
            seen[c] = sp
    for task, by_split in exports.items():
        owner = {}
        for sp, texts in by_split.items():
            for t in texts:
                k = norm_text(t)
                if k in owner and owner[k] != sp:
                    errs.append(f"{task}: text leaks between {owner[k]} and {sp}: {k[:60]!r}")
                owner[k] = sp
    return errs
