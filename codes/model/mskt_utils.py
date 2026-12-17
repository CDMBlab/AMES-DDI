import torch
import torch.nn.functional as F
from typing import Dict, List, Optional


class MSKTNeighborFinder:
    """Multi-Source & Top-K Knowledge Transfer (MSKT).

    - Multi-source: use multiple modality features (e.g., pubchem/morgan/alignn/mol).
    - Top-K: for unseen drugs, retrieve Top-K nearest seen drugs and aggregate their global embeddings.
    - Neighbor selection (Top-K) is computed from an equal-weight fused similarity for stability.
      Aggregation weights are computed on-the-fly with learnable modality weights.
    """

    def __init__(
        self,
        modality_feats: Dict[str, torch.Tensor],
        topk: int = 10,
        tau: float = 0.07,
    ):
        self.modality_feats = modality_feats
        self.modalities = list(modality_feats.keys())
        self.topk = int(topk)
        self.tau = float(tau)

        self._norm_feats: Dict[str, torch.Tensor] = {}
        self.seen_mask: Optional[torch.Tensor] = None
        self.seen_ids: Optional[torch.Tensor] = None
        self.neighbor_ids: Optional[torch.Tensor] = None  # [n_ent, K]

    def _get_norm(self, name: str) -> torch.Tensor:
        if name not in self._norm_feats:
            self._norm_feats[name] = F.normalize(self.modality_feats[name], p=2, dim=1)
        return self._norm_feats[name]

    @torch.no_grad()
    def build_cache(self, seen_ids: List[int], chunk_size: int = 256) -> None:
        device = next(iter(self.modality_feats.values())).device
        n_ent = next(iter(self.modality_feats.values())).shape[0]

        seen_ids_t = torch.as_tensor(seen_ids, dtype=torch.long, device=device)
        if seen_ids_t.numel() == 0:
            raise ValueError("seen_ids is empty; MSKT needs at least one seen drug id.")

        self.seen_ids = seen_ids_t
        self.seen_mask = torch.zeros(n_ent, dtype=torch.bool, device=device)
        self.seen_mask[seen_ids_t] = True

        k_eff = min(self.topk, int(seen_ids_t.numel()))
        cand_feats = {m: self._get_norm(m)[seen_ids_t] for m in self.modalities}
        neighbor_ids = torch.empty((n_ent, k_eff), dtype=torch.long, device=device)

        all_ids = torch.arange(n_ent, device=device)
        for start in range(0, n_ent, chunk_size):
            end = min(n_ent, start + chunk_size)
            q_ids = all_ids[start:end]
            fused = None
            for m in self.modalities:
                q = self._get_norm(m)[q_ids]
                c = cand_feats[m]
                sim = q @ c.t()
                fused = sim if fused is None else (fused + sim)
            fused = fused / float(len(self.modalities))
            _, topi = torch.topk(fused, k=k_eff, dim=1, largest=True, sorted=True)
            neighbor_ids[start:end] = seen_ids_t[topi]

        if self.seen_mask is not None:
            seen_idx = torch.nonzero(self.seen_mask, as_tuple=False).view(-1)
            if seen_idx.numel() > 0:
                neighbor_ids[seen_idx] = seen_idx.view(-1, 1).repeat(1, k_eff)

        if k_eff < self.topk:
            pad = neighbor_ids[:, :1].repeat(1, self.topk - k_eff)
            neighbor_ids = torch.cat([neighbor_ids, pad], dim=1)

        self.neighbor_ids = neighbor_ids

    def get_neighbors(self, drug_ids: torch.Tensor) -> torch.Tensor:
        if self.neighbor_ids is None:
            raise RuntimeError("MSKT cache not built. Call model.set_seen_drugs(...) first.")
        return self.neighbor_ids[drug_ids.long()]

    def compute_neighbor_stats(
        self,
        drug_ids: torch.Tensor,
        neighbor_ids: torch.Tensor,
        modality_logits: torch.Tensor,
    ):
        """Return (alpha, confidence) for Top-K neighbors.

        confidence is a soft [0,1] estimate of how trustworthy the transfer is.
        """
        w = torch.softmax(modality_logits, dim=0)
        drug_ids = drug_ids.long()
        neighbor_ids = neighbor_ids.long()

        fused = None
        for mi, m in enumerate(self.modalities):
            q = self._get_norm(m)[drug_ids]
            n = self._get_norm(m)[neighbor_ids]
            sim = (q.unsqueeze(1) * n).sum(dim=-1)
            fused = w[mi] * sim if fused is None else (fused + w[mi] * sim)

        alpha = torch.softmax(fused / self.tau, dim=1)
        conf = (alpha * ((fused + 1.0) * 0.5).clamp(min=0.0, max=1.0)).sum(dim=1)
        return alpha, conf

    def compute_pair_similarity(
        self,
        drug_ids: torch.Tensor,
        ref_ids: torch.Tensor,
        modality_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Confidence-like fused similarity for arbitrary drug/reference pairs."""
        w = torch.softmax(modality_logits, dim=0)
        drug_ids = drug_ids.long()
        ref_ids = ref_ids.long()

        fused = None
        for mi, m in enumerate(self.modalities):
            q = self._get_norm(m)[drug_ids]
            r = self._get_norm(m)[ref_ids]
            sim = (q * r).sum(dim=-1)
            fused = w[mi] * sim if fused is None else (fused + w[mi] * sim)

        return ((fused + 1.0) * 0.5).clamp(min=0.0, max=1.0)

    def compute_neighbor_weights(
        self,
        drug_ids: torch.Tensor,
        neighbor_ids: torch.Tensor,
        modality_logits: torch.Tensor,
    ) -> torch.Tensor:
        alpha, _ = self.compute_neighbor_stats(drug_ids, neighbor_ids, modality_logits)
        return alpha
