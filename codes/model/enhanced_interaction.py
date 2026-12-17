import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadCrossAttention(nn.Module):
    """Multi-head cross-attention between drug1 and drug2 features.

    Captures fine-grained interactions between two drugs at the feature level.
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, drug1_emb: torch.Tensor, drug2_emb: torch.Tensor):
        """
        Args:
            drug1_emb: [batch_size, dim]
            drug2_emb: [batch_size, dim]

        Returns:
            attended_drug1: [batch_size, dim]
            attended_drug2: [batch_size, dim]
        """
        batch_size = drug1_emb.shape[0]

        # Project to Q, K, V
        q1 = self.q_proj(drug1_emb).view(batch_size, self.num_heads, self.head_dim)
        k2 = self.k_proj(drug2_emb).view(batch_size, self.num_heads, self.head_dim)
        v2 = self.v_proj(drug2_emb).view(batch_size, self.num_heads, self.head_dim)

        q2 = self.q_proj(drug2_emb).view(batch_size, self.num_heads, self.head_dim)
        k1 = self.k_proj(drug1_emb).view(batch_size, self.num_heads, self.head_dim)
        v1 = self.v_proj(drug1_emb).view(batch_size, self.num_heads, self.head_dim)

        # Attention: drug1 attends to drug2
        attn_12 = torch.einsum('bhd,bhd->bh', q1, k2) * self.scale
        attn_12 = F.softmax(attn_12, dim=-1)
        attn_12 = self.dropout(attn_12)
        out1 = torch.einsum('bh,bhd->bhd', attn_12, v2).reshape(batch_size, self.dim)

        # Attention: drug2 attends to drug1
        attn_21 = torch.einsum('bhd,bhd->bh', q2, k1) * self.scale
        attn_21 = F.softmax(attn_21, dim=-1)
        attn_21 = self.dropout(attn_21)
        out2 = torch.einsum('bh,bhd->bhd', attn_21, v1).reshape(batch_size, self.dim)

        # Project back
        attended_drug1 = self.out_proj(out1)
        attended_drug2 = self.out_proj(out2)

        return attended_drug1, attended_drug2


class BilinearInteraction(nn.Module):
    """Bilinear interaction layer for drug pair modeling.

    Captures multiplicative interactions: drug1^T W drug2
    """

    def __init__(self, dim: int, out_dim: int = None):
        super().__init__()
        out_dim = out_dim or dim
        self.bilinear = nn.Bilinear(dim, dim, out_dim)

    def forward(self, drug1_emb: torch.Tensor, drug2_emb: torch.Tensor):
        return self.bilinear(drug1_emb, drug2_emb)


class EnhancedPairInteraction(nn.Module):
    """Enhanced drug pair interaction module combining multiple interaction types.

    Combines:
    - Element-wise product
    - Element-wise difference
    - Bilinear interaction
    - Cross-attention
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = MultiHeadCrossAttention(dim, num_heads, dropout)
        self.bilinear = BilinearInteraction(dim, out_dim=dim)

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(dim * 5, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim * 2),
        )

    def forward(self, drug1_emb: torch.Tensor, drug2_emb: torch.Tensor):
        """
        Args:
            drug1_emb: [batch_size, dim]
            drug2_emb: [batch_size, dim]

        Returns:
            interaction_features: [batch_size, dim*2]
        """
        # Cross-attention
        attn1, attn2 = self.cross_attn(drug1_emb, drug2_emb)

        # Bilinear
        bilinear_out = self.bilinear(drug1_emb, drug2_emb)

        # Element-wise operations
        prod = drug1_emb * drug2_emb
        diff = torch.abs(drug1_emb - drug2_emb)

        # Concatenate all interactions (5 * dim)
        all_interactions = torch.cat([attn1, attn2, bilinear_out, prod, diff], dim=1)

        # Fuse
        interaction_features = self.fusion(all_interactions)

        return interaction_features
