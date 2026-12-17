# -*- coding: utf-8 -*-
"""LTF: Long-Tail Friendly Learning utilities for MRLF-DDI.

This module is designed to be drop-in and compatible with older PyTorch versions.
It avoids `label_smoothing` argument to keep maximum compatibility.

Fixes in this version:
- Class-balanced weights are normalized over *present* classes only and clamped.
- Focal loss computes pt from log-softmax (NOT from weighted CE), preventing collapse.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_bincount(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    labels = labels.detach()
    if labels.is_cuda:
        labels = labels.cpu()
    labels = labels.to(torch.long).view(-1)
    counts = torch.bincount(labels, minlength=num_classes).to(torch.float32)
    return counts


def effective_num_class_weights(
    labels: torch.Tensor,
    num_classes: int,
    beta: float = 0.9999,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Class-Balanced weights using effective number of samples.

    w_i = (1 - beta) / (1 - beta^{n_i})

    Notes:
    - Empty classes (n_i=0) get weight 0.
    - We normalize over *present* classes only to avoid inflating weights when
      some classes do not appear in the current fold.
    - We clamp to keep training stable on extremely long-tailed folds.
    """
    counts = _safe_bincount(labels, num_classes)

    effective = 1.0 - torch.pow(torch.tensor(beta, dtype=torch.float32), counts)
    weights = (1.0 - beta) / (effective + eps)
    weights = torch.where(counts > 0, weights, torch.zeros_like(weights))

    nonzero = counts > 0
    if torch.any(nonzero):
        s = weights[nonzero].sum().clamp_min(eps)
        weights = weights * (nonzero.sum().to(torch.float32) / s)

    # Safety clamp
    weights = torch.clamp(weights, min=0.0, max=10.0)
    return weights


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional per-class alpha (weights).

    IMPORTANT: pt must be computed from *probabilities* (softmax), not from a
    weighted CE value. Otherwise pt is not a probability and training can collapse.

    loss = alpha_y * (1-pt)^gamma * (-log pt)
    """

    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None, eps: float = 1e-8):
        super().__init__()
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.register_buffer("weight_buf", weight if weight is not None else torch.tensor([]))

    @property
    def weight(self) -> Optional[torch.Tensor]:
        return None if self.weight_buf.numel() == 0 else self.weight_buf

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.to(torch.long)

        # log pt from log-softmax
        logp = F.log_softmax(logits, dim=1)
        logpt = logp.gather(1, target.view(-1, 1)).squeeze(1)
        pt = logpt.exp().clamp(min=self.eps, max=1.0 - self.eps)

        loss = (1.0 - pt) ** self.gamma * (-logpt)

        if self.weight is not None:
            alpha = self.weight.gather(0, target)
            loss = alpha * loss

        return loss.mean()


class LogitAdjustedCrossEntropy(nn.Module):
    """Logit-adjusted CE for long-tailed classification.

    CE(logits + tau * log(prior), y)
    prior is estimated from training labels.
    """

    def __init__(self, prior: torch.Tensor, tau: float = 1.0, eps: float = 1e-12):
        super().__init__()
        prior = prior.to(torch.float32)
        prior = prior / prior.sum().clamp_min(eps)
        self.register_buffer("log_prior", torch.log(prior.clamp_min(eps)))
        self.tau = float(tau)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        adj = logits + self.tau * self.log_prior
        return F.cross_entropy(adj, target)


@dataclass
class LTFConfig:
    loss_type: str = "cb_focal"   # ce | cb_ce | cb_focal | logit_adjusted
    cb_beta: float = 0.9999
    focal_gamma: float = 2.0
    focal_alpha_max: float = 3.0  # clamp alpha for focal stability
    la_tau: float = 1.0


def build_ltf_loss(
    train_labels: torch.Tensor,
    num_classes: int,
    device: torch.device,
    cfg: LTFConfig,
) -> nn.Module:
    loss_type = (cfg.loss_type or "ce").lower()

    if loss_type == "ce":
        return nn.CrossEntropyLoss()

    if loss_type in ("cb_ce", "cb_focal"):
        w = effective_num_class_weights(train_labels, num_classes=num_classes, beta=cfg.cb_beta).to(device)
        if loss_type == "cb_ce":
            return nn.CrossEntropyLoss(weight=w)

        # Focal can become unstable when alpha weights are too large.
        # Clamp and renormalize alpha over present classes only.
        alpha_max = float(getattr(cfg, "focal_alpha_max", 3.0))
        if alpha_max > 0:
            w = torch.clamp(w, min=0.0, max=alpha_max)
            present = w > 0
            if torch.any(present):
                s = w[present].sum().clamp_min(1e-12)
                w = w * (present.sum().to(torch.float32) / s)

        return FocalLoss(gamma=cfg.focal_gamma, weight=w)

    if loss_type == "logit_adjusted":
        counts = _safe_bincount(train_labels, num_classes=num_classes).to(torch.float32)
        prior = counts / counts.sum().clamp_min(1e-12)
        return LogitAdjustedCrossEntropy(prior=prior.to(device), tau=cfg.la_tau)

    return nn.CrossEntropyLoss()
