import torch
import torch.nn as nn
import numpy as np


class ManifoldMixup(nn.Module):
    """Manifold Mixup for drug pair embeddings.

    Performs mixup in the embedding space to generate synthetic training samples.
    This improves generalization and helps with long-tail DDI types.
    """

    def __init__(self, alpha: float = 0.4, mix_prob: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.mix_prob = mix_prob

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor, training: bool = True):
        """
        Args:
            embeddings: [batch_size, emb_dim]
            labels: [batch_size] - class labels
            training: whether in training mode

        Returns:
            mixed_embeddings, mixed_labels (one-hot), lambda_mix
        """
        if not training or np.random.rand() > self.mix_prob:
            # No mixup, return original
            return embeddings, F.one_hot(labels, num_classes=86).float(), torch.ones(embeddings.shape[0], device=embeddings.device)

        batch_size = embeddings.shape[0]
        device = embeddings.device

        # Sample lambda from Beta distribution
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0

        # Random permutation
        index = torch.randperm(batch_size, device=device)

        # Mix embeddings
        mixed_embeddings = lam * embeddings + (1 - lam) * embeddings[index]

        # Mix labels (soft labels)
        labels_onehot = F.one_hot(labels, num_classes=86).float()
        mixed_labels = lam * labels_onehot + (1 - lam) * labels_onehot[index]

        lambda_vec = torch.full((batch_size,), lam, device=device)

        return mixed_embeddings, mixed_labels, lambda_vec


class AdaptiveMixup(nn.Module):
    """Adaptive Mixup that adjusts mixing strength based on class frequency.

    Applies stronger mixup to rare DDI types to improve their representation.
    """

    def __init__(self, num_classes: int = 86, alpha_base: float = 0.4, alpha_rare: float = 1.0, mix_prob: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.alpha_base = alpha_base
        self.alpha_rare = alpha_rare
        self.mix_prob = mix_prob
        self.class_freq = None

    def set_class_freq(self, labels: torch.Tensor):
        """Compute class frequency from training labels."""
        counts = torch.bincount(labels.cpu().long(), minlength=self.num_classes).float()
        self.class_freq = counts / counts.sum()

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor, training: bool = True):
        if not training or np.random.rand() > self.mix_prob:
            return embeddings, F.one_hot(labels, num_classes=self.num_classes).float(), torch.ones(embeddings.shape[0], device=embeddings.device)

        batch_size = embeddings.shape[0]
        device = embeddings.device

        # Adaptive alpha based on class rarity
        if self.class_freq is not None:
            freq = self.class_freq[labels.cpu().long()].to(device)
            # Rare classes get higher alpha (more mixing)
            alpha = self.alpha_base + (self.alpha_rare - self.alpha_base) * (1.0 - freq / freq.max())
            # Sample per-sample lambda
            lam = torch.from_numpy(np.random.beta(alpha.cpu().numpy(), alpha.cpu().numpy())).float().to(device)
        else:
            lam = torch.full((batch_size,), np.random.beta(self.alpha_base, self.alpha_base), device=device)

        # Random permutation
        index = torch.randperm(batch_size, device=device)

        # Mix embeddings with per-sample lambda
        lam_expanded = lam.view(-1, 1)
        mixed_embeddings = lam_expanded * embeddings + (1 - lam_expanded) * embeddings[index]

        # Mix labels
        labels_onehot = F.one_hot(labels, num_classes=self.num_classes).float()
        mixed_labels = lam_expanded * labels_onehot + (1 - lam_expanded) * labels_onehot[index]

        return mixed_embeddings, mixed_labels, lam


import torch.nn.functional as F


class CutMixDrug(nn.Module):
    """CutMix-style augmentation for drug features.

    Randomly replaces part of one drug's features with another's.
    Useful for multi-modal drug features (morgan, alignn, mol, pubchem).
    """

    def __init__(self, alpha: float = 1.0, mix_prob: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.mix_prob = mix_prob

    def forward(self, drug_features: torch.Tensor, labels: torch.Tensor, training: bool = True):
        """
        Args:
            drug_features: [batch_size, feature_dim]
            labels: [batch_size]

        Returns:
            mixed_features, mixed_labels, lambda
        """
        if not training or np.random.rand() > self.mix_prob:
            return drug_features, F.one_hot(labels, num_classes=86).float(), torch.ones(drug_features.shape[0], device=drug_features.device)

        batch_size, feat_dim = drug_features.shape
        device = drug_features.device

        # Sample lambda
        lam = np.random.beta(self.alpha, self.alpha)

        # Random permutation
        index = torch.randperm(batch_size, device=device)

        # Determine cut position
        cut_pos = int(feat_dim * lam)

        # Create mixed features
        mixed_features = drug_features.clone()
        mixed_features[:, cut_pos:] = drug_features[index, cut_pos:]

        # Mix labels
        labels_onehot = F.one_hot(labels, num_classes=86).float()
        mixed_labels = lam * labels_onehot + (1 - lam) * labels_onehot[index]

        lambda_vec = torch.full((batch_size,), lam, device=device)

        return mixed_features, mixed_labels, lambda_vec
