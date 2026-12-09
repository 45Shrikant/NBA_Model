"""Paraphrase DELEXICALIZED templates (run on Colab GPU).

Model: primary humarin/chatgpt_paraphraser_on_T5_base (config gpu.paraphrase_model);
fallback Vamsi/T5_Paraphrase_Paws (config gpu.paraphrase_fallback) if the primary fails.
Placeholders are protected by swapping them for rare tokens (e.g. {BUDGET} -> XBUDGETX)
before generation and swapping back after.

Filters: every placeholder preserved exactly once (same multiset as the original), cosine
similarity to the original in [sim_min, sim_max] (sentence-transformers/all-MiniLM-L6-v2),
not a duplicate (of the original, other paraphrases, or any existing template),
para_min_tokens..para_max_tokens tokens.

Input : data/interim/templates_for_paraphrase.jsonl  {id, template, intent, sentiment, pool}
Output: data/interim/paraphrased_templates.jsonl     {id, orig_id, template, intent, sentiment, pool, sim, source}
Resumable by orig_id.

Usage: python gpu/paraphrase_templates.py [--limit 200]
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.common import load_config, path, read_jsonl  # noqa: E402

PH = re.compile(r"\{([A-Z]+)\}")
TOK = re.compile(r"X([A-Z]+)X")


def protect(t):
    return PH.sub(lambda m: f"X{m.group(1)}X", t)


def unprotect(t):
    return TOK.sub(lambda m: "{" + m.group(1) + "}", t)


def load_model(cfg, dev):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    for name in (cfg["gpu"]["paraphrase_model"], cfg["gpu"]["paraphrase_fallback"]):
        try:
            tok = AutoTokenizer.from_pretrained(name)
            mod = AutoModelForSeq2SeqLM.from_pretrained(name).to(dev)
            if dev == "cuda":
                mod = mod.half()
            mod.eval()
            print("loaded", name)
            return tok, mod, name
        except Exception as e:
            print(f"could not load {name}: {str(e)[:200]}")
    raise SystemExit("no paraphrase model")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config()
    g = cfg["gpu"]
    src = read_jsonl(path(cfg, "interim", "templates_for_paraphrase.jsonl"))
    out_p = path(cfg, "interim", "paraphrased_templates.jsonl")
    prev = read_jsonl(out_p)
    done = {r["orig_id"] for r in prev} | {r["orig_id"] for r in read_jsonl(path(cfg, "interim", "paraphrase_done.jsonl"))}
    todo = [r for r in src if r["id"] not in done and len(r["template"].split()) >= g.get("para_min_orig_tokens", 4)]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(src)} templates, {len(done)} done, processing {len(todo)}")
    if not todo:
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, mod, name = load_model(cfg, dev)
    from sentence_transformers import SentenceTransformer, util
    emb = SentenceTransformer(g["embed_model"], device=dev)
    seen = {r["template"].lower() for r in src} | {r["template"].lower() for r in prev}
    n = g["paraphrases_per_template"]
    bs = max(4, g["batch_size"] // 2)
    kept_total = 0
    prefix = "paraphrase: " if "chatgpt_paraphraser" in name or "Paws" in name else ""
    with open(out_p, "a", encoding="utf-8") as f, open(path(cfg, "interim", "paraphrase_done.jsonl"), "a",
                                                      encoding="utf-8") as fd, torch.no_grad():
        for s in tqdm(range(0, len(todo), bs)):
            batch = todo[s:s + bs]
            inputs = tok([prefix + protect(r["template"]) for r in batch], return_tensors="pt", padding=True,
                         truncation=True, max_length=96).to(dev)
            try:  # diverse beam search (as on the humarin model card)
                outs = mod.generate(**inputs, max_length=96, num_beams=max(5, n), num_beam_groups=max(5, n),
                                    num_return_sequences=n, diversity_penalty=3.0, repetition_penalty=10.0,
                                    no_repeat_ngram_size=2)
            except Exception:  # newer transformers dropped group beam search -> nucleus sampling
                outs = mod.generate(**inputs, max_length=96, do_sample=True, top_p=0.92, temperature=0.9,
                                    num_return_sequences=n, repetition_penalty=1.5, no_repeat_ngram_size=2)
            dec = tok.batch_decode(outs, skip_special_tokens=True)
            for i, r in enumerate(batch):
                cands = [unprotect(c.strip()) for c in dec[i * n:(i + 1) * n]]
                want = Counter(PH.findall(r["template"]))
                cands = [c for c in cands if Counter(PH.findall(c)) == want
                         and g["para_min_tokens"] <= len(c.split()) <= g["para_max_tokens"]
                         and c.lower() not in seen]
                if cands:
                    e = emb.encode([r["template"]] + cands, convert_to_tensor=True, normalize_embeddings=True)
                    sims = util.cos_sim(e[0:1], e[1:])[0].tolist()
                    for j, (c, sim) in enumerate(zip(cands, sims)):
                        if g["sim_min"] <= sim <= g["sim_max"] and c.lower() not in seen:
                            seen.add(c.lower())
                            f.write(json.dumps({"id": f"pp-{r['id']}-{j}", "orig_id": r["id"], "template": c,
                                                "intent": r["intent"], "sentiment": r["sentiment"],
                                                "pool": r["pool"], "sim": round(sim, 4), "source": "paraphrase",
                                                "model": name}, ensure_ascii=False) + "\n")
                            kept_total += 1
                fd.write(json.dumps({"orig_id": r["id"]}) + "\n")
            f.flush()
            fd.flush()
    print(f"kept {kept_total} paraphrases for {len(todo)} templates -> {out_p}")


if __name__ == "__main__":
    main()
