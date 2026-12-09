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
