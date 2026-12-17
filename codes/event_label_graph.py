# -*- coding: utf-8 -*-
"""Event Semantic Label Graph Regularization (ESLG).

Supports two event-text encoders:
  1) TF-IDF: lightweight, no external model dependency.
  2) BioBERT: biomedical pretrained language model, recommended for final experiments.

BioBERT mode uses only the fixed textual descriptions of DDI event labels and
therefore does not use train/test samples or test labels. It is safe for S0/S1/S2.

Example:
  --eslg_encoder biobert --eslg_biobert_model dmis-lab/biobert-base-cased-v1.1

If your server cannot access HuggingFace, download the BioBERT model in advance
and pass the local directory, e.g.:
  --eslg_biobert_model /root/models/biobert-base-cased-v1.1
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:  # pragma: no cover
    TfidfVectorizer = None
    cosine_similarity = None


def _normalise_text(s: str) -> str:
    s = str(s)
    # Remove placeholder asymmetry while keeping pharmacological terms.
    return (
        s.replace("drug A", "drug")
        .replace("drug B", "drug")
        .replace("DRUG", "drug")
        .replace("Drug", "drug")
        .replace("#Drug1", "drug")
        .replace("#Drug2", "drug")
        .strip()
    )


def _read_event_texts(data_root: str | Path, dataset: str, num_classes: int) -> List[str]:
    data_root = Path(data_root)
    dataset = dataset.lower()
    if dataset in {"deng", "ddimdl"} or num_classes == 65:
        candidates = [data_root / "DDIMDL_DDI_event.csv"]
        one_based = True
    else:
        candidates = [data_root / "DDI_event.csv", data_root / "Drugbank_DDI_event.csv"]
        one_based = False

    path: Optional[Path] = None
    for p in candidates:
        if p.exists():
            path = p
            break
    if path is None:
        raise FileNotFoundError(
            f"Cannot find DDI event description file under {data_root}. Tried: {candidates}"
        )

    df = pd.read_csv(path, header=None)
    rows: List[Tuple[int, str]] = []
    for _, row in df.iterrows():
        try:
            idx = int(row.iloc[0])
        except Exception:
            continue
        text = str(row.iloc[1]) if len(row) > 1 else str(row.iloc[0])
        if one_based:
            idx -= 1
        if 0 <= idx < num_classes:
            rows.append((idx, _normalise_text(text)))

    texts = [""] * num_classes
    for idx, text in rows:
        texts[idx] = text
    missing = [i for i, t in enumerate(texts) if not t]
    if missing:
        for i in missing:
            texts[i] = f"DDI event class {i}"
    return texts


def _row_topk_normalize(sim: np.ndarray, topk: int, eps: float = 1e-8) -> np.ndarray:
    sim = np.asarray(sim, dtype=np.float32)
    sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
    sim = np.maximum(sim, 0.0)
    n = sim.shape[0]
    np.fill_diagonal(sim, 1.0)
    k = int(max(0, min(topk, n - 1)))
    sparse = np.zeros_like(sim, dtype=np.float32)
    for i in range(n):
        order = np.argsort(-sim[i])
        keep = [i]
        for j in order:
            if j == i:
                continue
            keep.append(int(j))
            if len(keep) >= k + 1:
                break
        sparse[i, keep] = sim[i, keep]
    sparse = sparse / (sparse.sum(axis=1, keepdims=True) + eps)
    return sparse.astype(np.float32)


def _tfidf_embeddings(texts: List[str]) -> np.ndarray:
    if TfidfVectorizer is None:
        raise ImportError("sklearn is required for --eslg_encoder tfidf")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_\-]+\b",
    )
    x = vectorizer.fit_transform(texts)
    return x.astype(np.float32)


def _cache_path(cache_dir: str | Path, dataset: str, num_classes: int, encoder: str, model_name: str, pooling: str) -> Path:
    cache_dir = Path(cache_dir)
    safe_model = hashlib.md5(str(model_name).encode("utf-8")).hexdigest()[:10]
    return cache_dir / f"eslg_{dataset.lower()}_{num_classes}_{encoder}_{pooling}_{safe_model}.npy"


def _biobert_embeddings(
    texts: List[str],
    model_name_or_path: str,
    device: str | torch.device = "cpu",
    pooling: str = "cls",
    max_length: int = 96,
    batch_size: int = 16,
    cache_path: Optional[Path] = None,
) -> np.ndarray:
    if cache_path is not None and cache_path.exists():
        return np.load(cache_path).astype(np.float32)

    try:
        from transformers import AutoModel, AutoTokenizer
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "BioBERT encoder requires transformers. Install with: pip install transformers"
        ) from e

    device = torch.device(device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        model = AutoModel.from_pretrained(model_name_or_path)
    except Exception as e:
        raise RuntimeError(
            "Failed to load BioBERT model. If the server cannot access HuggingFace, "
            "download the model beforehand and pass the local directory through "
            "--eslg_biobert_model /path/to/biobert. Original error: " + str(e)
        ) from e

    model.to(device)
    model.eval()
    all_embs = []
    pooling = pooling.lower()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            batch = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            hidden = out.last_hidden_state
            if pooling == "mean":
                mask = batch["attention_mask"].unsqueeze(-1).float()
                emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            else:
                # BioBERT/BERT [CLS] embedding.
                emb = hidden[:, 0, :]
            emb = F.normalize(emb, p=2, dim=1)
            all_embs.append(emb.detach().cpu().numpy())

    embs = np.concatenate(all_embs, axis=0).astype(np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embs)
    # free GPU memory early
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embs


def build_semantic_adjacency(
    data_root: str | Path,
    dataset: str,
    num_classes: int,
    topk: int = 6,
    eps: float = 1e-8,
    encoder: str = "tfidf",
    biobert_model: str = "dmis-lab/biobert-base-cased-v1.1",
    biobert_pooling: str = "cls",
    biobert_device: str | torch.device = "cpu",
    cache_dir: str | Path | None = None,
) -> np.ndarray:
    texts = _read_event_texts(data_root, dataset, num_classes)
    encoder = str(encoder).lower()

    if encoder == "tfidf":
        if TfidfVectorizer is None or cosine_similarity is None:
            adj = np.eye(num_classes, dtype=np.float32)
            return adj
        x = _tfidf_embeddings([t.lower() for t in texts])
        sim = cosine_similarity(x).astype(np.float32)
    elif encoder in {"biobert", "bert"}:
        if cache_dir is None:
            cache_dir = Path(data_root) / "drugfeatures"
        cpath = _cache_path(cache_dir, dataset, num_classes, "biobert", biobert_model, biobert_pooling)
        embs = _biobert_embeddings(
            texts=texts,
            model_name_or_path=biobert_model,
            device=biobert_device,
            pooling=biobert_pooling,
            cache_path=cpath,
        )
        sim = np.matmul(embs, embs.T).astype(np.float32)
    else:
        raise ValueError(f"Unknown eslg encoder: {encoder}. Use 'tfidf' or 'biobert'.")

    return _row_topk_normalize(sim, topk=topk, eps=eps)


class EventSemanticLabelGraphRegularizer(nn.Module):
    """Soft semantic target regularizer over the DDI event label graph.

    For hard labels y:
        target = (1-alpha) * one_hot(y) + alpha * A_label[y]

    For Mixup soft labels Y:
        target = (1-alpha) * Y + alpha * (Y @ A_label)
    """

    def __init__(self, adjacency: torch.Tensor, alpha: float = 0.10, eps: float = 1e-8):
        super().__init__()
        self.register_buffer("adjacency", adjacency.float())
        self.alpha = float(alpha)
        self.eps = float(eps)

    @property
    def num_classes(self) -> int:
        return int(self.adjacency.shape[0])

    def semantic_target(self, labels_or_targets: torch.Tensor) -> torch.Tensor:
        if labels_or_targets.dim() == 1:
            hard = labels_or_targets.long()
            y = F.one_hot(hard, num_classes=self.num_classes).float()
        else:
            y = labels_or_targets.float()
        sem = torch.matmul(y, self.adjacency)
        target = (1.0 - self.alpha) * y + self.alpha * sem
        target = target / (target.sum(dim=1, keepdim=True) + self.eps)
        return target

    def forward(self, logits: torch.Tensor, labels_or_targets: torch.Tensor) -> torch.Tensor:
        target = self.semantic_target(labels_or_targets).to(logits.device)
        log_probs = F.log_softmax(logits, dim=1)
        return -(target * log_probs).sum(dim=1).mean()

    def diffuse_logits(self, logits: torch.Tensor, gamma: float = 0.0) -> torch.Tensor:
        gamma = float(gamma)
        if gamma <= 0:
            return logits
        a = self.adjacency.to(logits.device)
        return logits + gamma * torch.matmul(logits, a.t())


def build_event_label_graph_regularizer(
    data_root: str | Path,
    dataset: str,
    num_classes: int,
    device: torch.device | str,
    topk: int = 6,
    alpha: float = 0.10,
    encoder: str = "tfidf",
    biobert_model: str = "dmis-lab/biobert-base-cased-v1.1",
    biobert_pooling: str = "cls",
    biobert_device: str | torch.device = "cpu",
    cache_dir: str | Path | None = None,
) -> EventSemanticLabelGraphRegularizer:
    adj = build_semantic_adjacency(
        data_root=data_root,
        dataset=dataset,
        num_classes=num_classes,
        topk=topk,
        encoder=encoder,
        biobert_model=biobert_model,
        biobert_pooling=biobert_pooling,
        biobert_device=biobert_device,
        cache_dir=cache_dir,
    )
    reg = EventSemanticLabelGraphRegularizer(
        torch.tensor(adj, dtype=torch.float32, device=device),
        alpha=alpha,
    )
    return reg.to(device)
