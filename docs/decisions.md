# Design decisions

1. **Destination style is a `destination` span.** Phrases like "a hill station" or "somewhere with beaches" are tagged as `destination` with normalized value `STYLE:<X>` (e.g. `STYLE:HILLS`). There is no separate style slot in the locked schema, and the NBA rules need a place to store the answer to ASK_DESTINATION_STYLE.
2. **Budget spans include approximators** ("under 50k", "around 40 thousand", "50-60k"). Normalized budget is an integer in INR; for ranges and "under/max/within" it is the upper bound.
3. **Duration is normalized to days.** "N nights" -> N+1 days, "a week" -> 7, "weekend" -> 2, "long weekend" -> 3, "5D/4N" -> 5.
4. **Dates are normalized to canonical strings**: `January`, `March 15`, `December (late)`, `May (early)`, `December 20-25`, `NEXT_MONTH`, `NEXT_WEEK`, `THIS_WEEKEND`, or a festival/holiday name (`Diwali`, `Summer vacation`, ...).
5. **Activities accumulate**: `preferred_activities` in the state is a `; `-joined sorted set of canonical activity names; new activities are added, never removed.
6. **Core slots** (for stage computation) = destination, budget, travel_dates, duration, preferred_activities. Accommodation is optional (it is reported as missing but no NBA action asks for it).
7. **Entities carry an extra `value` field** (normalized value) in master.jsonl so the state can be re-derived and validated.
8. **Data folders are committed** (raw/interim/processed/review) so the Colab notebook can clone the repo and use the same inputs.
