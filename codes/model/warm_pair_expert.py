import torch
import torch.nn as nn


class WarmPairExpert(nn.Module):
    """Residual pair expert for warm / semi-warm drug pairs.

    The final classification layer is zero-initialized, so the module starts as an
    exact no-op and only adds a residual logit correction if training finds it useful.
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int = 86, dropout: float = 0.10, alpha: float = 0.75):
        super().__init__()
        self.alpha = float(alpha)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(p=float(dropout)),
        )
        self.out = nn.Linear(hidden_dim, num_classes)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, pair_feat: torch.Tensor, pair_warm: torch.Tensor) -> torch.Tensor:
        pair_warm = pair_warm.clamp(min=0.0, max=1.0)
        delta = self.out(self.mlp(pair_feat))
        return self.alpha * pair_warm * delta
