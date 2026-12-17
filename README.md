# AMES-DDI

**Adaptive Multi-View Interaction Modeling with Event Semantic Supervision for Drug–Drug Interaction Event Prediction**

AMES-DDI is a deep learning framework for predicting drug–drug interaction (DDI) events. It integrates individual drug, global graph, and local interaction views through adaptive multi-view modeling. An event semantic label graph constructed using BioBERT provides auxiliary supervision during training. Frequency-aware Mixup and supervised contrastive learning further enhance drug-pair representations.

## Requirements

- Python 3.10+
- PyTorch
- DGL
- PyTorch Geometric
- NumPy, pandas, scikit-learn
- Transformers

Install PyTorch, DGL, and PyTorch Geometric versions compatible with your CUDA environment. Install the remaining dependencies with:

```bash
pip install numpy pandas scikit-learn transformers
```

## Datasets

The `data/` directory contains the Ryu (86 event types) and Deng (65 event types) datasets, drug features, event descriptions, and five-fold data splits for three evaluation scenarios:

- **S0:** Both drugs are seen during training.
- **S1:** One drug is unseen during training.
- **S2:** Both drugs are unseen during training.

## Training

Run the following commands from the repository root. Each training script performs five-fold cross-validation using its corresponding data splits.

```bash
cd codes


# Deng dataset
python Gridsearch_cross5_final_train_S0_Deng.py
python Gridsearch_cross5_final_train_S1_Deng.py
python Gridsearch_cross5_final_train_S2_Deng.py
```

The scripts support configurable learning rates, epochs, batch sizes, and semantic supervision parameters. The default semantic encoder is `dmis-lab/biobert-base-cased-v1.1`. For offline use, specify a local BioBERT directory with `--eslg_biobert_model`.

## Evaluation

After training, use the corresponding evaluation script in `codes/`, for example:

```bash
python Gridsearch_S0_test.py
python Gridsearch_Deng_S0_test.py
```

Ensure checkpoint names and model settings match those used during training. For Deng S1, adjust the checkpoint path in `Gridsearch_Deng_S1_test.py` to match the saved training checkpoints before evaluation.
