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
