import torch
import torch.nn as nn


class ViewGatingFusion(nn.Module):
    """Confidence-adaptive residual fusion for 3 views.

    Compared with the original softmax weighting, this module preserves the base
    feature magnitude by outputting residual scales around 1.0, which is much
    safer for S0 while still allowing stronger global/local adaptation on colder
    S1/S2 pairs.
    """

    def __init__(self, view_dim: int, hidden_dim: int = None, dropout: float = 0.0, residual_scale: float = 0.40):
        super().__init__()
        hidden_dim = int(hidden_dim or view_dim)
        self.residual_scale = float(residual_scale)
        self.net = nn.Sequential(
            nn.Linear(view_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, 3),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        h_global: torch.Tensor,
        h_individual: torch.Tensor,
        h_local: torch.Tensor,
        pair_warm: torch.Tensor = None,
    ):
        x = torch.cat([h_global, h_individual, h_local], dim=1)
        delta = torch.tanh(self.net(x))

        if pair_warm is None:
            pair_warm = torch.ones((x.shape[0], 1), dtype=x.dtype, device=x.device)
        pair_warm = pair_warm.clamp(min=0.0, max=1.0)
        pair_cold = 1.0 - pair_warm

        # S0 / warm pairs: keep global close to baseline, allow more individual refinement.
        # S1/S2 / colder pairs: strengthen global/local correction while softening the individual path.
        strength_g = 0.25 + 0.75 * pair_cold
        strength_i = 0.25 + 0.75 * pair_warm
        strength_l = 0.50 + 0.50 * pair_cold

        scale_g = 1.0 + self.residual_scale * strength_g * delta[:, 0:1]
        scale_i = 1.0 + self.residual_scale * strength_i * delta[:, 1:2]
        scale_l = 1.0 + self.residual_scale * strength_l * delta[:, 2:3]
        return scale_g, scale_i, scale_l
