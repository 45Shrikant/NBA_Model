# PROGRESS

## Stage 1 - scaffold, schema, gazetteers
- Done: config.yaml, src/common.py (labels + master schema), gazetteers (123 destinations, 60 activities, 25 accommodation types, 6 motivations), src/slots.py (samplers + segment-based template rendering).
- Tests: tests/test_slots.py passes.
- Next: public seeds + template mining.
- Known issues: none yet.

## Stage 2 - public seeds + template mining
- Done: src/public_seeds.py loads CLINC150 (`clinc/clinc_oos` plus), MASSIVE en-US (parquet branch + SetFit label names), MultiWOZ 2.2 (parquet branch), SGD (parquet branch, first shard), tweet_eval (style only). Original IDs `clinc_oos`, `AmazonScience/massive` (script), `pfb30/multi_woz_v22` (script) fail with datasets 5.x, so parquet branches / namespaced IDs are used.
- src/mine_templates.py delexicalizes mapped spans; drops utterances with unmapped named spans. Small run: 573 templates from 1000 seeds (47 with placeholders).
- Known issues: MultiWOZ 2.2 categorical slots (area, stars, day) have no spans, so many mined templates have 0 placeholders. Mined/public rows are excluded from the NER export (incomplete span annotation for our schema).
- Next: hand-written templates + noise.

## Stage 3 - hand-written templates + noise
- Done: intents.yaml (>=30 templates per intent, 12 intents), replies_to_actions.yaml (replies per NBA action: direct/partial/multi/vague/deflect/irritated + post-package categories), openers.yaml, objections.yaml; src/noise.py (segment-based noise, offsets rebuilt), src/templates.py (banks + generator + rule-based sentiment adjustment).
- Tests: 10,000 noisy generations keep offsets valid and token-aligned (tests/test_noise.py).
- Next: Colab GPU scripts.

## Stage 4 - Colab GPU scripts
- Done: gpu/weak_label_intent.py, gpu/verify_sentiment.py, gpu/paraphrase_templates.py (batched, fp16, no_grad, resumable, model fallbacks), gpu/COLAB_RUN_ME.md.
- Not run here (no GPU). A local CPU smoke test failed on an environment issue (installing `datasets` pulled huggingface-hub 2.x, incompatible with the installed transformers); upgrading transformers locally. Colab installs fresh versions.
- Known issue: diverse beam search may be unavailable in newer transformers; script falls back to nucleus sampling.

## Stage 5 - state, NBA rules, simulator
- Done: src/state.py, src/nba_rules.py (rules R1-R7 incl. post-package R4b and a fallback R7; optional Gemini hook), src/simulate.py (8 scenarios, 4 sales styles, personas, label-conflict registry, single-message pools).
- 300-conversation trial: 1651 turns, all 11 NBA actions and 5 stages present; EXPLORE_BONDING_ACTIVITIES was rare (21) -> raised its style weights.
- Tests: tests/test_state_nba.py covers every rule branch.
- Next: validation, splits, exports, report, build orchestrator.

## Stage 6 - validation, exports, report
- Done: src/validate.py (labels, offsets, full state/stage/NBA replay, handoff/quotation/re-ask checks, conflicting duplicates, MinHash near-dup), src/export.py (splits, intent/sentiment/NER/NBA exports, gold templates, review sample), src/report.py, src/build.py, docs/labeling_guide.md, README.md.
- Full run (no GPU, no API key): 900 conversations, 4,827 NBA turns, 1,087 single messages; 0 validation errors; near-dup rate 5.1%; 49.1% of turns slot-free; no class below min_per_class=100. Numbers: docs/dataset_report.md.
- Tests: 17 pass (offsets after noise, BIO round trip, state merge, every NBA rule, simulator passes validate, determinism, split leakage, GPU-merge path).
- Known issues: GPU stage not yet run (needs Colab); public-seed intents are keyword-rule labels until zero-shot labels are merged; sentiment is ~80% NEUTRAL; GREETING is the smallest intent class.
- Next (user): run gpu/COLAB_RUN_ME.md, then `python -m src.build --merge-gpu-outputs`; review data/review/*.csv; fill gold templates.

## GPU smoke test (Colab T4, --limit 200)
- All three scripts ran: zero-shot 110 kept / 90 low-confidence; 420 paraphrases for 200 templates; 14 confident sentiment disagreements.
- Issue: paraphrases with sim 0.70-0.79 and of very short templates drifted in meaning ("good evening team" -> "The team had a great evening."). Fix: sim_min 0.80, skip templates < 4 tokens, and the same filter is re-applied at merge time.

## GPU outputs merged (full Colab run)
- Inputs: 18,063 zero-shot items (9,059 kept), 8,402 paraphrases (all sim >= 0.80), 4,429 sentiment checks (289 confident disagreements -> data/review/sentiment_disagreements.csv).
- Fix before merging: paraphrases of mined public templates now take the zero-shot label of their source template (dropped if it was low-confidence) and are excluded from NER (unannotated place names).
- Result (`--merge-gpu-outputs`): 900 conversations, 5,028 NBA turns, 1,057 single messages, 4,686 intent/sentiment rows, 4,281 NER rows; sources template 76.7% / paraphrase 19.7% / public_seed 3.6%; 0 validation errors; near-dup 4.6%; no class below 100.
- Known issue: a few placeholder paraphrases read unnaturally ("I believe it is located near Rs 130k"); catch them in manual review.

## Training scripts
- Done: train/train_text_clf.py (intent/sentiment), train/train_ner.py, train/train_nba.py, train/TRAIN_COLAB.md. Plain PyTorch loops (no Trainer/accelerate), best epoch by val score, eval on val/test/gold.
- Smoke tests on CPU passed for all three transformer scripts (DistilBERT/RoBERTa, small subsets); NER reached val micro-F1 0.88 on 500 rows/4 epochs, so decoding works. Smoke results were deleted.
- DeBERTa-v3 tokenizer needs sentencepiece/tiktoken conversion in transformers 5.x -> default backbone switched to roberta-base.
- NBA trained locally (logistic regression best by val): test accuracy 0.736, macro-F1 0.666, top-2 0.871, acceptable-action accuracy 0.977 vs majority baseline 0.212 (perfect-NLU assumption).
- Next: run train/TRAIN_COLAB.md cells 3-5 on Colab; fill gold sets for honest evaluation.

## Model training (Colab T4, roberta-base) - synthetic test split
- Intent: acc 0.960, macro-F1 0.957 (98.7 s). Sentiment: acc 0.974, macro-F1 0.945. NER: span micro-F1 0.986. NBA (logreg, CPU): acceptable-action acc 0.977, top-2 0.871.
- Fixed a collate bug (labels popped from dataset items -> KeyError on epoch 2).
- Gold-set evaluation still pending (gold files empty). Summary: results/README.md.
