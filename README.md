# MyYatra NLU + NBA dataset builder

Reproducible pipeline that builds a labelled English dataset for an AI travel sales agent:
per customer message **intent + sentiment + span entities + travel_type/motivation**, and per
conversation turn a **Next-Best-Action** label with the session state. It combines public datasets,
hand-written templates, realism noise, a rule-based conversation simulator and (optionally) GPU NLP
models run on Colab. Everything is seeded (`seed: 42`) and configured in `config.yaml`.

## Setup
```
pip install datasets pandas numpy pyyaml scikit-learn sentence-transformers transformers torch nltk tqdm pytest
```

## Commands
```
python -m src.build --all --small        # tiny smoke run (~1 min)
python -m src.build --all                # full run; no GPU outputs or API key needed
python -m src.build --merge-gpu-outputs  # after copying Colab outputs into data/interim/
pytest -q
```
Options: `--skip-seeds` reuses `data/raw/public_seeds.jsonl` (no downloads); `--nba-labeler gemini`
uses Gemini (env `GEMINI_API_KEY`, capped and cached) only on turns with several acceptable actions.

## Stages (what `--all` runs)
1. `src/public_seeds.py` - loads CLINC150, MASSIVE, MultiWOZ 2.2, SGD, tweet_eval (each skipped if it fails) -> `data/raw/public_seeds.jsonl`
2. `src/mine_templates.py` - delexicalizes annotated utterances -> `data/interim/mined_templates.jsonl`
3. `src/simulate.py` - personas x scenarios x sales styles -> conversations + single-message pools (`data/interim/`)
4. `src/validate.py` - label, offset, state-replay, NBA-rule, duplicate and near-duplicate checks (fails loudly)
5. `src/export.py` - splits (by conversation; stratified for single messages; text-level leakage removal) and exports
6. `src/report.py` - `docs/dataset_report.md` (computed numbers only)

GPU stage (Colab): see `gpu/COLAB_RUN_ME.md`.

## Outputs (`data/processed/`)
| file | content |
|---|---|
| `master.jsonl`, `master_{train,val,test}.jsonl` | one row per customer turn, full schema (see `src/common.py`) |
| `single_messages.jsonl` | standalone labelled messages used to balance intents |
| `intent_*.csv`, `sentiment_*.csv` | `text,label` |
| `ner_*.jsonl` | word tokens, BIO tags, token char offsets, entity spans (use `is_split_into_words=True` + `word_ids()` with HF fast tokenizers) |
| `nba_*.csv` | 15 NBA feature/label columns + `acceptable_actions, conv_id, turn` |
| `splits.json` | split membership and dedup/leakage counts |
| `gold_template_*.csv` | empty templates for hand-written gold test sets |

`data/review/review_sample.csv` is a stratified sample for manual correction.

## Docs
`docs/labeling_guide.md` (labels, topic rule, NBA playbook), `docs/decisions.md`, `docs/dataset_report.md`, `PROGRESS.md`.

## Training (`train/`)
| script | model | where |
|---|---|---|
| `train/train_text_clf.py --task intent\|sentiment` | fine-tuned `roberta-base`, class-weighted | Colab GPU |
| `train/train_ner.py` | `roberta-base` token classification (BIO), span-level F1 | Colab GPU |
| `train/train_nba.py` | logistic regression / random forest / gradient boosting on session features | CPU |

Steps: `train/TRAIN_COLAB.md`. Metrics go to `results/<task>/metrics.json`; models to `models/` (git-ignored).

## Agent (`agent/`)

```
customer text -> NLU (intent, sentiment, entities)  -> session state + stage
             -> NBA (classifier, limited to playbook-allowed actions) -> package match / quote / handoff
             -> reply (Gemini if GEMINI_API_KEY is set, else templates)
```

```bash
python -m agent.cli             # terminal chat; prints the full analysis + NBA for every message
streamlit run agent/app.py      # review UI: NBA output + analysis under every message
python -m pytest tests/test_agent.py
```

- Trained models are used when present: `models/intent`, `models/sentiment`, `models/ner` (the
  Hugging Face folders saved by `train/`, copied from Colab/Drive) and `models/nba/model.joblib`.
  Any missing model falls back to rules (gazetteers + regex), and the start-up line shows which ones are in use.
- Replies: copy `.env.example` to `.env` and set `GEMINI_API_KEY` (optional `GEMINI_MODEL`).
  Gemini only writes the wording for the chosen action from catalogue facts. It cannot change the action or invent prices.
- `resources/packages.yaml` is a **sample** catalogue with placeholder prices. Replace it with real packages.
