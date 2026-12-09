# Training on Google Colab (T4 GPU)

Runtime -> Change runtime type -> **T4 GPU**. Run the cells in order. Total about 15-25 min.

## Cell 1 - get the latest code + data
```python
from google.colab import drive
drive.mount('/content/drive')
import os
if not os.path.exists('/content/myyatra'):
    !git clone https://github.com/45Shrikant/NBA_Model.git /content/myyatra
%cd /content/myyatra
!git pull
```

## Cell 2 - install
```python
!pip install -q "transformers>=4.40" scikit-learn pyyaml tqdm
import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

## Cell 3 - intent model (~3-5 min)
```python
!python train/train_text_clf.py --task intent
```

## Cell 4 - sentiment model (~3-5 min)
```python
!python train/train_text_clf.py --task sentiment --epochs 4
```

## Cell 5 - NER model (~4-6 min)
```python
!python train/train_ner.py
```

## Cell 6 - NBA model (CPU, ~1 min)
```python
!python train/train_nba.py
!python train/train_nba.py --text   # optional comparison: + TF-IDF of the message (overwrites results/nba)
```

## Cell 7 - save results and models to Drive
```python
!mkdir -p /content/drive/MyDrive/myyatra_training
!cp -r results models /content/drive/MyDrive/myyatra_training/
!cat results/*/metrics.json | head -c 3000
```

## Bring back
Download `MyDrive/myyatra_training/results/` into `TravelAgent/results/` (the small metric files; commit them).
Keep `models/` on Drive or locally - model weights (~500 MB each) are git-ignored.

## Notes
- Default backbone: `roberta-base` (ships a ready fast tokenizer). Try `--model distilbert-base-uncased` (faster)
  or `--model microsoft/deberta-v3-base` (needs `pip install sentencepiece tiktoken`).
- Each script keeps the epoch with the best validation score, then reports val, test and gold.
- **Gold results** appear automatically once `data/processed/gold_template_messages.csv` (intent, sentiment, NER)
  and `data/processed/gold_template_nba.csv` (NBA) have rows. In `entities_json` write e.g.
  `[["destination","goa"],["budget","40k"]]`; offsets are found automatically.
- Synthetic test scores are optimistic (same template families as train). Report gold-set scores next to them.
