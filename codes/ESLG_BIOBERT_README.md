# ESLG-BioBERT: DDI Event Semantic Label Graph

This version upgrades ESLG from TF-IDF event-text encoding to optional BioBERT encoding.

## What changed

- `event_label_graph.py` supports:
  - `--eslg_encoder biobert`
  - `--eslg_encoder tfidf`
- BioBERT builds the event-label graph from DDI event description text only.
- No train/test samples or test labels are used when building the label graph.
- BioBERT embeddings are cached under `../data/drugfeatures/`, for example:
  - `eslg_deng_65_biobert_cls_xxxxx.npy`

## Requirements

```bash
pip install transformers
```

If your server cannot access HuggingFace, download BioBERT on another machine and copy it to the server, then pass the local path:

```bash
--eslg_biobert_model /root/models/biobert-base-cased-v1.1
```

Default model:

```text
dmis-lab/biobert-base-cased-v1.1
```

## Deng S2 example

```bash
CUDA_VISIBLE_DEVICES=0 python Gridsearch_cross5_final_train_S2_Deng.py \
  --n_epochs 50 \
  --use_eslg 1 \
  --eslg_encoder biobert \
  --eslg_biobert_model dmis-lab/biobert-base-cased-v1.1 \
  --eslg_lambda 0.05 \
  --eslg_alpha 0.10 \
  --eslg_topk 6 \
  --eslg_logit_gamma 0.0
```

## Fallback lightweight version

```bash
CUDA_VISIBLE_DEVICES=0 python Gridsearch_cross5_final_train_S2_Deng.py \
  --n_epochs 50 \
  --use_eslg 1 \
  --eslg_encoder tfidf \
  --eslg_lambda 0.05 \
  --eslg_alpha 0.10 \
  --eslg_topk 6
```

## Suggested ablation

1. `--use_eslg 0`
2. `--use_eslg 1 --eslg_encoder tfidf`
3. `--use_eslg 1 --eslg_encoder biobert`

Keep `--eslg_logit_gamma 0.0` for the strictest training-only regularization.
