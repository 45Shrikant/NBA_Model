"""Conversation simulator + single-message pools.

Outputs (interim):
  data/interim/conversations.jsonl    one master-schema row per customer turn
  data/interim/single_messages.jsonl  standalone labelled messages (intent/sentiment/NER exports)
"""
from __future__ import annotations

import copy
import random
from collections import Counter, defaultdict

from . import slots
from .common import (ASK_ACTIONS, INTENTS, TERMINAL_ACTIONS, log, norm_text, path, read_jsonl,
                     rng_for, write_jsonl)
from .nba_rules import GeminiLabeler, acceptable, choose
from .state import SessionState, extractions_from_message
from .templates import (generate, intent_bank, objection_bank, opener_bank, reply_bank)

PARAPHRASE_PROB = 0.35   # chance to use a paraphrase of a template when paraphrases exist
MIN_PUBLIC_POOL = 20     # an intent uses public-seed templates only if it has at least this many
PUBLIC_SHARE = 0.25      # share of single-pool messages drawn from public-seed templates (when available)


# ----------------------------------------------------------------------------- template pools
class Pools:
    def __init__(self, cfg: dict, use_gpu: bool):
        self.intent = {i: [{**e, "intent": i} for e in lst] for i, lst in intent_bank().items()}
        self.reply = copy.deepcopy(reply_bank())
        self.opener = copy.deepcopy(opener_bank())
        self.objection = copy.deepcopy(objection_bank())
        self.para: dict[str, list] = defaultdict(list)
        self.public: dict[str, list] = defaultdict(list)
        self.public_label_source = "none"
        mined = read_jsonl(path(cfg, "interim", "mined_templates.jsonl"))
        weak = {}
        wl = read_jsonl(path(cfg, "interim", "weak_labels.jsonl")) if use_gpu else []
        if wl:
            weak = {r["id"][4:]: r for r in wl if r["id"].startswith("tpl:")}
            self.public_label_source = "zero_shot"
        elif mined:
            self.public_label_source = "keyword_rules"
        for m in mined:
            if weak:
                w = weak.get(m["id"])
                intent = w["label"] if w and w["kept"] else None
            else:
                intent = m.get("kw_intent")
            if intent:
                self.public[intent].append({
                    "id": "mn-" + m["id"], "template": m["template"], "intent": intent,
                    "sentiment": "NEGATIVE" if intent == "PACKAGE_OBJECTION" else "NEUTRAL",
                    "source": "public_seed", "label_source": self.public_label_source})
        if use_gpu:
            g = cfg["gpu"]
            orig_len = {t["id"]: len(t["template"].split())
                        for t in read_jsonl(path(cfg, "interim", "templates_for_paraphrase.jsonl"))}
            for p in read_jsonl(path(cfg, "interim", "paraphrased_templates.jsonl")):
                # re-apply the current quality filter (outputs may come from an older, looser run)
                if p.get("sim", 1.0) < g["sim_min"] or p.get("sim", 0.0) > g["sim_max"]:
                    continue
                if orig_len.get(p["orig_id"], 99) < g.get("para_min_orig_tokens", 4):
                    continue
                entry = {"id": p["id"], "template": p["template"], "intent": p["intent"],
                         "sentiment": p["sentiment"], "source": "paraphrase", "label_source": "template"}
                pool = p["pool"]
                if p["orig_id"].startswith("mn-"):
                    # paraphrase of a mined public template: carry the original's weak label, not the
                    # keyword label it was paraphrased with; drop it if the original was low-confidence.
                    # Mined text may contain unannotated place names -> excluded from NER.
                    entry["from_public"] = True
                    if weak:
                        w = weak.get(p["orig_id"][3:])
                        if not w or not w["kept"]:
                            continue
                        entry["intent"] = w["label"]
                        entry["label_source"] = "zero_shot"
                    else:
                        entry["label_source"] = "keyword_rules"
                    entry["sentiment"] = "NEGATIVE" if entry["intent"] == "PACKAGE_OBJECTION" else "NEUTRAL"
                    pool = f"intent:{entry['intent']}"
                self.para[pool].append(entry)

    def pick(self, key: str, base: list, rng: random.Random) -> dict:
        if self.para.get(key) and rng.random() < PARAPHRASE_PROB:
            return rng.choice(self.para[key])
        return rng.choice(base)


# ----------------------------------------------------------------------------- persona
def make_persona(rng: random.Random, cfg: dict, scenario: str) -> dict:
    pc = cfg["simulation"]["persona"]
    tt = rng.choices(["FAMILY", "COUPLE", "FRIENDS", "SOLO"], [0.35, 0.25, 0.25, 0.15])[0]
    mot = rng.choice(["RELAXATION", "WORK_STRESS", "ADVENTURE", "CELEBRATION", "SIGHTSEEING", "SPIRITUAL"])
    if rng.random() < pc["knows_destination_prob"]:
        dest = slots.sample_destination(rng)
        style = "STYLE:" + slots.dest_index()[dest]["style"]
    else:
        style = slots.sample_style(rng)
        dest = style
    acts = rng.sample(list(slots.activities()), rng.randint(2, 3))
    u = lambda a, b: rng.uniform(a, b)  # noqa: E731
    return {
        "travel_type": tt, "travel_motivation": mot, "destination": dest, "style": style,
        "budget": slots.sample_budget(rng), "travel_dates": slots.sample_dates(rng),
        "duration": slots.sample_duration(rng), "activities": acts,
        "accommodation_preference": slots.sample_accommodation(rng)
        if rng.random() < pc["mentions_accommodation_prob"] else None,
        "multi": u(*pc["volunteer_multi_prob"]), "vague": u(*pc["vague_prob"]),
        "price_sensitivity": u(*pc["price_sensitivity"]), "patience": u(*pc["patience"]),
    }


def persona_values(p: dict, rng: random.Random) -> dict:
    acts = p["activities"][:]
    rng.shuffle(acts)
    v = {k: p[k] for k in ("destination", "budget", "travel_dates", "duration", "travel_type",
                           "travel_motivation", "style")}
    v["preferred_activities"] = acts
    v["accommodation_preference"] = p["accommodation_preference"] or slots.sample_accommodation(rng)
    return v


# ----------------------------------------------------------------------------- generation with label-conflict guard
class Generator:
    def __init__(self, cfg: dict, pools: Pools):
        self.cfg = cfg
        self.pools = pools
        self.noise = cfg["noise"]
        self.registry: dict[str, tuple] = {}
        self.tries = cfg["simulation"]["max_resample_on_conflict"]

    def make(self, options: list[tuple[str, list]], values: dict, rng: random.Random,
             require_new: bool = False) -> dict:
        """options: [(pool_key, entries), ...] in fallback order."""
        m = None
        for key, entries in options:
            if not entries:
                continue
            for _ in range(self.tries):
                e = self.pools.pick(key, entries, rng)
                m = generate(e, values, rng, self.noise)
                m["label_source_intent"] = e.get("label_source", "template")
                m["ner_ok"] = e.get("source") != "public_seed" and not e.get("from_public")
                k = norm_text(m["text"])
                prev = self.registry.get(k)
                if prev is None or (prev == (m["intent"], m["sentiment"]) and not require_new):
                    self.registry[k] = (m["intent"], m["sentiment"])
                    return m
        if m is not None and self.registry.get(norm_text(m["text"])) not in (None, (m["intent"], m["sentiment"])):
            m["qa_flags"].append("label_conflict_unresolved")
        elif m is not None:
            self.registry[norm_text(m["text"])] = (m["intent"], m["sentiment"])
        return m


# ----------------------------------------------------------------------------- customer behaviour
OPENER_MIX = {
    "standard": {"greeting": 0.35, "vague": 0.3, "medium": 0.3, "package": 0.05},
    "rich_opener": {"rich": 0.85, "medium": 0.15},
    "price_objection": {"greeting": 0.2, "medium": 0.4, "rich": 0.3, "package": 0.1},
    "double_objection": {"greeting": 0.2, "medium": 0.4, "rich": 0.3, "package": 0.1},
    "direct_human": {"human": 1.0},
    "quick_booking": {"booking": 0.7, "rich": 0.3},
    "vague_customer": {"greeting": 0.5, "vague": 0.5},
    "frustrated": {"frustrated": 0.8, "medium": 0.2},
}


def _wchoice(rng, d: dict):
    ks = [k for k, v in d.items() if v > 0]
    return rng.choices(ks, [d[k] for k in ks])[0]


def ask_reply_category(action, persona, scenario, st, rng, available):
    p = {"direct": 0.55, "partial": 0.12, "multi": persona["multi"] * 0.6, "vague": persona["vague"],
         "deflect": 0.06, "irritated": 0.015 + 0.03 * (1 - persona["patience"])}
    if scenario == "vague_customer":
        p["vague"] += 0.3
        p["deflect"] += 0.15
    if scenario == "frustrated":
        p["irritated"] += 0.25
    if scenario == "rich_opener":
        p["multi"] += 0.2
    if st.ask_counts[action] >= 2:  # this is a re-ask: customer now mostly answers
        p["vague"] *= 0.2
        p["deflect"] *= 0.2
    p = {k: v for k, v in p.items() if k in available}
    return _wchoice(rng, p)


def package_reply_category(action, persona, scenario, st, post_pkg_turns, rng):
    if action == "RECOMMEND_PACKAGE":
        if scenario in ("price_objection", "double_objection") and st.objections == 0:
            return "objection"
        if scenario == "quick_booking":
            return _wchoice(rng, {"accept": 0.85, "info": 0.15})
        p = {"accept": 0.40, "objection": 0.08 + 0.2 * persona["price_sensitivity"], "info": 0.14,
             "activity_q": 0.07, "accommodation_q": 0.07, "change": 0.05, "human": 0.03}
        if post_pkg_turns >= 2:
            p["accept"] += 0.5
        return _wchoice(rng, p)
    # SHOW_ALTERNATIVE
    if scenario == "double_objection" and st.objections < 2:
        return "objection"
    if scenario == "price_objection":
        return _wchoice(rng, {"accept": 0.75, "info": 0.15, "objection": 0.1})
    p = {"accept": 0.55, "objection": 0.2, "info": 0.15, "human": 0.1}
    if post_pkg_turns >= 3:
        p["accept"] += 0.4
    return _wchoice(rng, p)


def customer_message(gen: Generator, pools: Pools, action: str | None, persona: dict, scenario: str,
                     st: SessionState, post_pkg_turns: int, rng: random.Random) -> dict:
    values = persona_values(persona, rng)
    if action is None:  # opener
        cat = _wchoice(rng, OPENER_MIX[scenario])
        return gen.make([(f"opener:{cat}", pools.opener[cat])], values, rng)
    # occasional mid-conversation request for a human
    if action not in ("RECOMMEND_PACKAGE", "SHOW_ALTERNATIVE") and rng.random() < 0.02:
        return gen.make([("intent:HUMAN_ASSISTANCE", pools.intent["HUMAN_ASSISTANCE"])], values, rng)
    if action in ASK_ACTIONS or action == "OPEN_DISCOVERY":
        cats = pools.reply[action]
        cat = ask_reply_category(action, persona, scenario, st, rng, set(cats))
        opts = [(f"reply:{action}:{cat}", cats[cat])] + [(f"reply:{action}:{c}", cats[c]) for c in cats if c != cat]
        return gen.make(opts, values, rng)
    cat = package_reply_category(action, persona, scenario, st, post_pkg_turns, rng)
    cats = pools.reply[action]
    if cat == "objection":
        if scenario == "price_objection" or rng.random() < persona["price_sensitivity"]:
            opts = [("objection:price", pools.objection["price"])]
        else:
            sub = rng.choice(["quality", "fit"])
            opts = [(f"objection:{sub}", pools.objection[sub])]
        opts.append((f"reply:{action}:objection", cats["objection"]))
        return gen.make(opts, values, rng)
    if cat == "change":
        # customer changes a requirement; update the hidden goal first
        if rng.random() < 0.5:
            persona["travel_dates"] = slots.sample_dates(rng)
            entries = [e for e in cats["change"] if e["intent"] == "DATE_ENQUIRY"]
        else:
            persona["budget"] = max(10000, int(persona["budget"] * 0.8) // 5000 * 5000)
            entries = [e for e in cats["change"] if e["intent"] == "BUDGET_ENQUIRY"]
        return gen.make([(f"reply:{action}:change", entries)], persona_values(persona, rng), rng)
    if cat not in cats:
        cat = "info"
    return gen.make([(f"reply:{action}:{cat}", cats[cat])], values, rng)


# ----------------------------------------------------------------------------- conversations
def simulate_conversation(i: int, cfg: dict, pools: Pools, gen: Generator, gemini) -> list[dict]:
    sim = cfg["simulation"]
    rng = rng_for(cfg["seed"], "conv", i)
    scenario = _wchoice(rng, sim["scenarios"])
    style = _wchoice(rng, sim["sales_style_weights"])
    weights = sim["sales_styles"][style]
    persona = make_persona(rng, cfg, scenario)
    st = SessionState()
    rows, action, post_pkg = [], None, 0
    conv_id = f"c{i:05d}"
    for turn in range(1, sim["max_turns"] + 1):
        m = customer_message(gen, pools, action, persona, scenario, st, post_pkg, rng)
        ex = extractions_from_message(m["entities"], m["travel_type"], m["travel_motivation"])
        st.merge(ex)
        st.observe(m["intent"], m["sentiment"])
        stage = st.conversation_stage()
        acc, rule, default = acceptable(st, {"intent": m["intent"], "sentiment": m["sentiment"],
                                             "has_info": bool(ex)}, cfg)
        label, label_src = choose(acc, default, weights, rng), "rules"
        if gemini is not None and len(acc) > 1:
            g = gemini.pick(st, m["text"], acc)
            if g:
                label, label_src = g, "gemini"
        rows.append({
            "conv_id": conv_id, "turn": turn, "speaker": "customer", "text": m["text"],
            "intent": m["intent"], "sentiment": m["sentiment"], "entities": m["entities"],
            "travel_type": m["travel_type"], "travel_motivation": m["travel_motivation"],
            "state_after": st.snapshot(), "missing_information": st.missing_information(),
            "conversation_stage": stage, "previous_action": st.previous_action,
            "next_best_action": label, "acceptable_actions": acc, "package_shown": st.package_shown,
            "source": m["source"], "qa_flags": m["qa_flags"],
            # extra provenance columns
            "scenario": scenario, "sales_style": style, "nba_rule": rule, "label_source": label_src,
            "template_id": m["template_id"], "noise": m["noise"], "ner_ok": m["ner_ok"],
        })
        if st.package_shown and action in ("RECOMMEND_PACKAGE", "SHOW_ALTERNATIVE"):
            post_pkg += 1
        st.apply_action(label)
        action = label
        if label in TERMINAL_ACTIONS:
            break
    return rows


# ----------------------------------------------------------------------------- single-message pools
def build_single_pool(cfg: dict, pools: Pools, gen: Generator, conv_rows: list[dict]) -> list[dict]:
    sim = cfg["simulation"]
    have = Counter(r["intent"] for r in conv_rows)
    out = []
    for intent in INTENTS:
        rng = rng_for(cfg["seed"], "single", intent)
        need = max(sim["min_per_intent"] - have[intent], 0) + sim["single_pool_extra_per_intent"]
        for _ in range(need):
            opts = [(f"intent:{intent}", pools.intent[intent])]
            if len(pools.public.get(intent, [])) >= MIN_PUBLIC_POOL and rng.random() < PUBLIC_SHARE:
                opts.insert(0, (f"public:{intent}", pools.public[intent]))
            m = gen.make(opts, {}, rng, require_new=True)
            rec = {"msg_id": f"s{len(out):05d}", "text": m["text"], "intent": m["intent"],
                   "sentiment": m["sentiment"], "entities": m["entities"], "travel_type": m["travel_type"],
                   "travel_motivation": m["travel_motivation"], "source": m["source"],
                   "label_source": m.get("label_source_intent", "template"),
                   "ner_ok": m["ner_ok"], "template_id": m["template_id"],
                   "noise": m["noise"], "qa_flags": m["qa_flags"]}
            out.append(rec)
    return out


def build(cfg: dict, use_gpu: bool = False) -> tuple[list[dict], list[dict]]:
    pools = Pools(cfg, use_gpu)
    gen = Generator(cfg, pools)
    gemini = None
    if cfg.get("nba_labeler") == "gemini":
        g = GeminiLabeler(cfg)
        if g.available:
            gemini = g
        else:
            log("[simulate] nba_labeler=gemini but GEMINI_API_KEY not set -> using rules")
    rows = []
    for i in range(cfg["simulation"]["n_conversations"]):
        rows.extend(simulate_conversation(i, cfg, pools, gen, gemini))
    single = build_single_pool(cfg, pools, gen, rows)
    write_jsonl(path(cfg, "interim", "conversations.jsonl"), rows)
    write_jsonl(path(cfg, "interim", "single_messages.jsonl"), single)
    log(f"[simulate] {cfg['simulation']['n_conversations']} conversations, {len(rows)} turns, "
        f"{len(single)} single messages; paraphrase pools: {sum(len(v) for v in pools.para.values())}, "
        f"public templates: {sum(len(v) for v in pools.public.values())} ({pools.public_label_source})")
    return rows, single
