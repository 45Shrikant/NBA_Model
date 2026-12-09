"""Pipeline orchestrator.

python -m src.build --all --small        # tiny smoke run
python -m src.build --all                # full run (works without GPU outputs / API key)
python -m src.build --merge-gpu-outputs  # after bringing data/interim/* back from Colab
"""
from __future__ import annotations

import argparse
import sys
import time

from . import export, mine_templates, public_seeds, report, simulate, validate
from .common import load_config, log, path, read_jsonl, write_jsonl
from .templates import all_handwritten


def write_paraphrase_inputs(cfg) -> int:
    rows = [{"id": t["id"], "template": t["template"], "intent": t["intent"], "sentiment": t["sentiment"],
             "pool": t["pool"]} for t in all_handwritten()]
    for m in read_jsonl(path(cfg, "interim", "mined_templates.jsonl")):
        if m.get("kw_intent"):
            rows.append({"id": "mn-" + m["id"], "template": m["template"], "intent": m["kw_intent"],
                         "sentiment": "NEGATIVE" if m["kw_intent"] == "PACKAGE_OBJECTION" else "NEUTRAL",
                         "pool": f"intent:{m['kw_intent']}"})
    return write_jsonl(path(cfg, "interim", "templates_for_paraphrase.jsonl"), rows)


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="seeds -> mine -> simulate -> validate -> export -> report")
    ap.add_argument("--small", action="store_true", help="tiny smoke run")
    ap.add_argument("--merge-gpu-outputs", action="store_true",
                    help="use data/interim GPU outputs (paraphrases, weak labels); reuses existing public seeds")
    ap.add_argument("--skip-seeds", action="store_true", help="reuse data/raw/public_seeds.jsonl")
    ap.add_argument("--nba-labeler", choices=["rules", "gemini"], default=None)
    a = ap.parse_args(argv)
    if not (a.all or a.merge_gpu_outputs):
        ap.print_help()
        return 1
    cfg = load_config(small=a.small)
    if a.nba_labeler:
        cfg["nba_labeler"] = a.nba_labeler
    use_gpu = a.merge_gpu_outputs
    t0 = time.time()
    seeds_file = path(cfg, "raw", "public_seeds.jsonl")
    if a.skip_seeds or (use_gpu and seeds_file.exists()):
        log("[build] reusing existing public seeds")
    else:
        public_seeds.build(cfg)
        mine_templates.build(cfg)
    if not path(cfg, "interim", "mined_templates.jsonl").exists():
        mine_templates.build(cfg)
    n = write_paraphrase_inputs(cfg)
    log(f"[build] {n} templates written for GPU paraphrasing")
    conv, single = simulate.build(cfg, use_gpu=use_gpu)
    vstats = validate.validate_all(conv, single, cfg)
    log(f"[validate] OK: 0 errors, near-dup rate {vstats['near_dup']['rate']:.3f}, "
        f"no-slot share {vstats['no_slot_share']:.3f}, warnings {vstats['warnings']}")
    splits = export.export_all(conv, single, cfg)
    report.build_report(cfg, vstats, splits, use_gpu)
    log(f"[build] report -> docs/dataset_report.md ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
