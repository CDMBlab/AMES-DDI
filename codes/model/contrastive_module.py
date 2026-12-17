import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveDrugLearning(nn.Module):
    """Supervised contrastive learning for drug pair embeddings.

    Pulls together pairs with the same DDI type, pushes apart different types.
    This improves the discriminative power of learned embeddings.
    """

    def __init__(self, temperature: float = 0.07, base_temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor, mask=None):
        """
        Args:
            features: [batch_size, feature_dim] - normalized pair embeddings
            labels: [batch_size] - DDI type labels
            mask: optional mask for valid samples
        """
        device = features.device
        batch_size = features.shape[0]

        # Normalize features
        features = F.normalize(features, dim=1)

        # Compute similarity matrix
        anchor_dot_contrast = torch.div(
            torch.matmul(features, features.T),
            self.temperature
        )

        # For numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Create mask for positive pairs (same DDI type)
        labels = labels.contiguous().view(-1, 1)
        mask_pos = torch.eq(labels, labels.T).float().to(device)

        # Mask out self-contrast
        logits_mask = torch.scatter(
            torch.ones_like(mask_pos),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )
        mask_pos = mask_pos * logits_mask

        # Compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

        # Compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask_pos * log_prob).sum(1) / (mask_pos.sum(1) + 1e-12)

        # Loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.mean()

        return loss


class HierarchicalContrastiveLoss(nn.Module):
    """Hierarchical contrastive learning considering DDI severity levels.

    Some DDI types are more similar than others (e.g., both cause QT prolongation).
    This loss uses a soft similarity matrix instead of hard positive/negative.
    """

    def __init__(self, num_classes: int = 86, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        # Learnable class similarity matrix (symmetric)
        self.class_sim = nn.Parameter(torch.eye(num_classes))

    def forward(self, features: torch.Tensor, labels: torch.Tensor):
        """
        Args:
            features: [batch_size, feature_dim]
            labels: [batch_size]
        """
        features = F.normalize(features, dim=1)

        # Pairwise feature similarity
        feat_sim = torch.matmul(features, features.T) / self.temperature

        # Get class similarity for label pairs
        class_sim_matrix = torch.sigmoid(self.class_sim + self.class_sim.T)
        label_sim = class_sim_matrix[labels][:, labels]

        # Weighted contrastive loss
        exp_sim = torch.exp(feat_sim)
        pos_weight = label_sim
        neg_weight = 1.0 - label_sim

        # Mask diagonal
        mask = 1.0 - torch.eye(features.shape[0], device=features.device)

        numerator = (pos_weight * exp_sim * mask).sum(dim=1)
        denominator = (exp_sim * mask).sum(dim=1) + 1e-12

        loss = -torch.log(numerator / denominator + 1e-12).mean()
        return loss
