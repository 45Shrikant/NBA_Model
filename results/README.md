# Model results (synthetic test split)

All numbers come from `results/<task>/metrics.json`. Backbone `roberta-base` fine-tuned on Colab T4
(intent/sentiment/NER); NBA = logistic regression on CPU. Gold (hand-written) sets are still empty,
so there are no real-world numbers yet.

| model | test rows | accuracy | macro-F1 | other |
|---|---|---|---|---|
| Intent (12 classes) | 648 | 0.960 | 0.957 | weakest: INFORMATION_REQUEST F1 0.873, ACCOMMODATION_ENQUIRY 0.906 |
| Sentiment (3 classes) | 648 | 0.974 | 0.945 | 17 errors, mostly NEUTRAL vs POSITIVE/NEGATIVE |
| NER (6 slots, span exact match) | 600 msgs, 678 spans | - | 0.983 (slot macro) | micro P 0.987 / R 0.985 / F1 0.986 |
| NBA (11 actions) | 751 | 0.736 | 0.666 | top-2 0.871, acceptable-action accuracy 0.977 (majority baseline 0.212) |

Caveats
- Train and test are generated from the same template families, so these scores are optimistic.
- NBA uses dataset intent/sentiment as input (perfect-NLU assumption) and labels produced by the playbook rules.
- Some errors are label artefacts, e.g. "No thx. What is the price for tha train" is labelled POSITIVE because of the "thx" rule.
