"""Realistic-message noise applied to *segments* so entity offsets stay exact.

Segments are [text, slot_or_None, value]. Non-entity segments may be freely edited;
entity segments only change by lowercasing (and, rarely and flagged, a typo).
After noise, `slots.segments_to_text` rebuilds text + offsets.
"""
from __future__ import annotations

import random
import re

KEY_NEIGHBOURS = {
    "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wsdr", "f": "drtgvc", "g": "ftyhbv",
    "h": "gyujnb", "i": "ujko", "j": "huikmn", "k": "jiolm", "l": "kop", "m": "njk", "n": "bhjm",
    "o": "iklp", "p": "ol", "q": "wa", "r": "edft", "s": "awedxz", "t": "rfgy", "u": "yhji",
    "v": "cfgb", "w": "qase", "x": "zsdc", "y": "tghu", "z": "asx",
}
ABBREV = {
    "please": "pls", "you": "u", "your": "ur", "thanks": "thx", "thank you": "thx",
    "because": "bcz", "people": "ppl", "tomorrow": "tmrw", "are": "r", "okay": "ok",
    "what": "wat", "really": "rly", "message": "msg", "before": "b4", "with": "wid",
    "something": "smthng", "information": "info", "kindly": "kindly",
}
_ABBR_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, ABBREV), key=len, reverse=True)) + r")\b",
                      re.IGNORECASE)
FILLERS = ["hi sir, ", "hello team, ", "hi, ", "hey, ", "sir, ", "hello, ", "dear team, ", "hii "]
EMOJI = {"POSITIVE": ["😊", "🙂", "👍", "✨", "😍", "🙏"], "NEGATIVE": ["😕", "🙄", "😒", "😤"],
         "NEUTRAL": ["🙏", "🤔"]}
REPEATABLE = re.compile(r"\b(hi|hey|ok|okay|so|please|pls|yes|no|nice|plz|hello|thanks)\b", re.I)


def _keyboard_typo(word: str, rng: random.Random) -> str:
    idx = [i for i, c in enumerate(word) if c.lower() in KEY_NEIGHBOURS]
    if len(word) < 4 or not idx:
        return word
    i = rng.choice(idx[1:] or idx)
    op = rng.random()
    if op < 0.5:
        rep = rng.choice(KEY_NEIGHBOURS[word[i].lower()])
        return word[:i] + rep + word[i + 1:]
    if op < 0.75 and i < len(word) - 1:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return word[:i] + word[i + 1:]


def _typo_in_text(s: str, rng: random.Random) -> str:
    words = list(re.finditer(r"[A-Za-z]{4,}", s))
    if not words:
        return s
    m = rng.choice(words)
    return s[:m.start()] + _keyboard_typo(m.group(0), rng) + s[m.end():]


def _free(segs):
    return [i for i, s in enumerate(segs) if s[1] is None and s[0]]


def apply_noise(segs: list[list], cfg: dict, rng: random.Random, intent: str = "",
                sentiment: str = "NEUTRAL") -> tuple[list[list], list[str]]:
    segs = [list(s) for s in segs]
    ops: list[str] = []
    p = cfg

    if intent != "GREETING" and rng.random() < p["filler_opener"]:
        segs.insert(0, [rng.choice(FILLERS), None, None])
        ops.append("filler_opener")

    if rng.random() < p["abbreviations"] * 2:  # message-level gate, then per-word
        changed = False
        for i in _free(segs):
            def rep(m):
                nonlocal changed
                if rng.random() < p["abbreviations"]:
                    changed = True
                    return ABBREV[m.group(0).lower()]
                return m.group(0)
            segs[i][0] = _ABBR_RE.sub(rep, segs[i][0])
        if changed:
            ops.append("abbreviation")

    if rng.random() < p["typo"]:
        cand = [i for i in _free(segs) if re.search(r"[A-Za-z]{4,}", segs[i][0])]
        if cand:
            i = rng.choice(cand)
            new = _typo_in_text(segs[i][0], rng)
            if new != segs[i][0]:
                segs[i][0] = new
                ops.append("typo")

    if rng.random() < p["typo_in_entities"]:
        cand = [i for i, s in enumerate(segs) if s[1] in ("destination", "preferred_activities",
                                                          "accommodation_preference")
                and re.search(r"[A-Za-z]{4,}", s[0])]
        if cand:
            i = rng.choice(cand)
            new = _typo_in_text(segs[i][0], rng)
            if new != segs[i][0] and new.strip():
                segs[i][0] = new
                ops.append("typo_in_entity")

    if rng.random() < p["repeated_letters"]:
        for i in _free(segs):
            m = REPEATABLE.search(segs[i][0])
            if m:
                w = m.group(0)
                segs[i][0] = segs[i][0][:m.start()] + w + w[-1] * rng.randint(1, 3) + segs[i][0][m.end():]
                ops.append("repeated_letters")
                break

    if rng.random() < p["extra_spaces"]:
        cand = [i for i in _free(segs) if " " in segs[i][0].strip()]
        if cand:
            i = rng.choice(cand)
            s = segs[i][0]
            spaces = [k for k, c in enumerate(s) if c == " " and 0 < k < len(s) - 1]
            if spaces:
                k = rng.choice(spaces)
                segs[i][0] = s[:k] + "  " + s[k + 1:]
                ops.append("extra_spaces")

    if rng.random() < p["lowercase_all"]:
        for s in segs:
            s[0] = s[0].lower()
        ops.append("lowercase_all")

    if segs and segs[-1][1] is None and rng.random() < p["drop_final_punct"]:
        new = segs[-1][0].rstrip(".?!")
        if new != segs[-1][0]:
            segs[-1][0] = new
            ops.append("drop_final_punct")

    if rng.random() < p["emoji"]:
        segs.append([" " + rng.choice(EMOJI.get(sentiment, EMOJI["NEUTRAL"])), None, None])
        ops.append("emoji")

    # never leave an empty message or leading/trailing whitespace on the outside segments
    if segs and segs[0][1] is None:
        segs[0][0] = segs[0][0].lstrip()
    if segs and segs[-1][1] is None:
        segs[-1][0] = segs[-1][0].rstrip()
    segs = [s for s in segs if s[0] != "" or s[1]]
    return segs, ops
