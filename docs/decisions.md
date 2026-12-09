# Design decisions

1. **Destination style is a `destination` span.** Phrases like "a hill station" or "somewhere with beaches" are tagged as `destination` with normalized value `STYLE:<X>` (e.g. `STYLE:HILLS`). There is no separate style slot in the locked schema, and the NBA rules need a place to store the answer to ASK_DESTINATION_STYLE.
2. **Budget spans include approximators** ("under 50k", "around 40 thousand", "50-60k"). Normalized budget is an integer in INR; for ranges and "under/max/within" it is the upper bound.
3. **Duration is normalized to days.** "N nights" -> N+1 days, "a week" -> 7, "weekend" -> 2, "long weekend" -> 3, "5D/4N" -> 5.
4. **Dates are normalized to canonical strings**: `January`, `March 15`, `December (late)`, `May (early)`, `December 20-25`, `NEXT_MONTH`, `NEXT_WEEK`, `THIS_WEEKEND`, or a festival/holiday name (`Diwali`, `Summer vacation`, ...).
5. **Activities accumulate**: `preferred_activities` in the state is a `; `-joined sorted set of canonical activity names; new activities are added, never removed.
6. **Core slots** (for stage computation) = destination, budget, travel_dates, duration, preferred_activities. Accommodation is optional (it is reported as missing but no NBA action asks for it).
7. **Entities carry an extra `value` field** (normalized value) in master.jsonl so the state can be re-derived and validated.
8. **Data folders are committed** (raw/interim/processed/review) so the Colab notebook can clone the repo and use the same inputs.
9. **Public dataset IDs.** With `datasets` 5.x, script-based repos no longer load. Used: `clinc/clinc_oos` (plus), `AmazonScience/massive` parquet branch (`refs/convert/parquet`, en-US) joined with `SetFit/amazon_massive_intent_en-US` for intent names, `pfb30/multi_woz_v22` parquet branch, `google-research-datasets/schema_guided_dstc8` parquet branch (first train shard), `cardiffnlp/tweet_eval` (style only, never used as labels).
10. **Original-label mapping only for single-utterance datasets** (CLINC, MASSIVE). MultiWOZ/SGD active intents persist across turns, so their utterances get keyword-rule intents (or zero-shot labels after the GPU stage).
11. **Public/mined rows are excluded from the NER export** because their span annotation does not cover our slot schema (unannotated destinations, days, etc.).
12. **Extra post-package rule R4b.** The locked playbook has no action for answering questions after a package is shown; we label RECOMMEND_PACKAGE (re-present / adjust the package, Gemini answers the question) with SHOW_ALTERNATIVE as acceptable. **R7**: when every ask is exhausted (asked twice) we recommend with what is known.
13. **Label-conflict guard.** The generator keeps a registry of normalised text -> (intent, sentiment) and resamples a message whose text already exists with a different label, so the dataset has no conflicting duplicates. Bare "ok/yes/sure" are generated only as acceptance after a package (BOOKING_ENQUIRY).
14. **Text-level exports** (intent/sentiment/NER) are deduplicated: a normalised text belongs to the first split it appears in (train < val < test), and within-split exact duplicates are dropped. NBA exports are split by `conv_id` only and keep repeated short texts (the state differs).
15. **`previous_action` on the first turn is `NONE`.**
16. **Near-duplicate check** uses MinHash-LSH (32 perms, 8 bands) on token sets of unique messages with >= 4 tokens, verified by exact Jaccard >= 0.85; build fails above 20%.
17. **Sentiment rule adjustment** is deterministic on the final text (so identical texts always get identical sentiment); emoji noise is drawn from a sentiment-consistent set.
