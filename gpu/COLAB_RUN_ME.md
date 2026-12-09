# Running the GPU stage on Google Colab (free T4)

Runtime -> Change runtime type -> **T4 GPU**. Then run these cells in order.

The inputs these scripts read (`data/raw/public_seeds.jsonl`, `data/interim/mined_templates.jsonl`,
`data/interim/templates_for_paraphrase.jsonl`, `data/processed/master.jsonl`,
`data/processed/single_messages.jsonl`) are committed to the repo after a local
`python -m src.build --all` run, so push your repo before starting.

## Cell 1 - mount Drive and clone
```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/<YOUR_USER>/<YOUR_REPO>.git /content/myyatra
%cd /content/myyatra
```

## Cell 2 - install
```python
!pip install -q "transformers>=4.40" sentence-transformers datasets pyyaml tqdm sentencepiece protobuf
import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
```

## Cell 3 - smoke test (200 items each, ~2-4 min)
```python
!python gpu/weak_label_intent.py --limit 200
!python gpu/paraphrase_templates.py --limit 200
!python gpu/verify_sentiment.py --limit 200
!wc -l data/interim/weak_labels.jsonl data/interim/paraphrased_templates.jsonl data/interim/sentiment_check.jsonl
!head -n 3 data/interim/paraphrased_templates.jsonl
```
All three scripts are **resumable**: the full run below continues where the smoke test stopped.

## Cell 4 - full run
```python
!python gpu/weak_label_intent.py
!python gpu/paraphrase_templates.py
!python gpu/verify_sentiment.py
```
If Colab disconnects, re-run Cells 1-2 (skip the clone if the folder still exists) and Cell 4;
copy partial outputs to Drive first (Cell 5) if you want to keep them across sessions.

## Cell 5 - copy outputs to Drive
```python
!mkdir -p /content/drive/MyDrive/myyatra_gpu_outputs
!cp data/interim/weak_labels.jsonl data/interim/paraphrased_templates.jsonl data/interim/paraphrase_done.jsonl data/interim/sentiment_check.jsonl /content/drive/MyDrive/myyatra_gpu_outputs/
!cp data/review/low_conf_intent.csv data/review/sentiment_disagreements.csv /content/drive/MyDrive/myyatra_gpu_outputs/
!ls -la /content/drive/MyDrive/myyatra_gpu_outputs
```

## Bring the outputs back into the repo (on your machine)
1. Download the files from `MyDrive/myyatra_gpu_outputs/`.
2. Put the `.jsonl` files into `data/interim/` and the `.csv` files into `data/review/`.
3. Run:
```
python -m src.build --merge-gpu-outputs
pytest -q
```
`--merge-gpu-outputs` re-runs simulation/validation/export/report using paraphrased templates
(source=`paraphrase`) and zero-shot weak-labelled public utterances/templates (source=`public_seed`).
The sentiment check never changes labels; review `data/review/sentiment_disagreements.csv` by hand.

## Model fallbacks (automatic)
| script | primary | fallback |
|---|---|---|
| weak_label_intent.py | MoritzLaurer/deberta-v3-base-zeroshot-v2.0 | facebook/bart-large-mnli |
| verify_sentiment.py | cardiffnlp/twitter-roberta-base-sentiment-latest | cardiffnlp/twitter-roberta-base-sentiment |
| paraphrase_templates.py | humarin/chatgpt_paraphraser_on_T5_base | Vamsi/T5_Paraphrase_Paws |
