import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from model.gridsearch_crossModel import GCNModel
from model.gridsearch_SEmodel import SE_GNN
from model.mskt_utils import MSKTNeighborFinder
from model.view_gating import ViewGatingFusion
from model.warm_pair_expert import WarmPairExpert
from model.contrastive_module import ContrastiveDrugLearning
from model.mixup_augmentation import AdaptiveMixup
from model.enhanced_interaction import EnhancedPairInteraction


class model_S0(torch.nn.Module):
    """MRLF-DDI (S0) with optional MSKT: Multi-Source & Top-K Knowledge Transfer.

    Note:
      - S0 is not a cold-start split, so MSKT typically degenerates to identity mapping.
      - We still keep MSKT for codebase consistency & ablation (Top-1 vs Top-K).

    Usage:
        model = model_S0(...)
        model.set_seen_drugs(seen_ids, topk=10)
    """

    def __init__(self, device, index, dim, l, c, mskt_topk: int = 10, mskt_tau: float = 0.07):
        super(model_S0, self).__init__()
        self.dim = dim

        self.inter = GCNModel(dim, c)
        self.gnn = SE_GNN(dim, l)

        self.mlp = nn.ModuleList([
            nn.Linear(dim * 6, dim * 6),
            nn.ELU(),
            nn.Linear(dim * 6, 86),
        ])

        self.bn1 = torch.nn.BatchNorm1d(dim * 2)
        self.bn2 = torch.nn.BatchNorm1d(dim * 2)

        # -------------------------
        # View-gating fusion (global / individual / local)
        # -------------------------
        self.use_view_gating = True
        self.view_gate = ViewGatingFusion(view_dim=dim * 2, hidden_dim=dim * 2, dropout=0.0)
        self.warm_pair_expert = WarmPairExpert(in_dim=dim * 6, hidden_dim=dim * 6, num_classes=86, dropout=0.10, alpha=0.75)

        # -------------------------
        # Innovation modules
        # -------------------------
        self.contrastive_loss = ContrastiveDrugLearning(temperature=0.07)
        self.adaptive_mixup = AdaptiveMixup(num_classes=86, alpha_base=0.4, alpha_rare=1.0, mix_prob=0.5)
        self.enhanced_interaction = EnhancedPairInteraction(dim=dim, num_heads=4, dropout=0.1)

        # -------------------------
        # Multi-modal drug features
        # -------------------------
        pub_path = '../data/drugfeatures/drugs1559_pubchem86.npy'
        pub = torch.tensor(np.load(pub_path)).to(device).float()

        morgen_path = '../data/drugfeatures/drugs1559_morgen86.npy'
        morgen = torch.tensor(np.load(morgen_path)).to(device).float()

        alignn_path = '../data/drugfeatures/S0align_cross' + str(index) + '.npy'
        alignn = torch.tensor(np.load(alignn_path)).to(device).float()
        # min-max normalize alignn (as original implementation)
        x_min = alignn.min(dim=0).values
        x_max = alignn.max(dim=0).values
        alignn = (alignn - x_min) / (x_max - x_min + 1e-9)

        mol_path = '../data/drugfeatures/drugs1559_mol86.npy'
        mol = torch.tensor(np.load(mol_path)).to(device).float()

        # Keep each modality for MSKT similarity
        self._feat_pub = pub
        self._feat_morgan = morgen
        self._feat_alignn = alignn
        self._feat_mol = mol

        self.features = torch.cat((pub, morgen, alignn, mol), dim=1)

        # base entity embedding + feature projection
        self.features1 = nn.Embedding(1559, dim)
        self.fc1 = nn.Linear(self.features.shape[1], dim)

        # ID embedding mask:
        # 1 = seen drug in the training set, 0 = unseen drug.
        # It will be updated by set_seen_drugs() for each fold.
        self.register_buffer(
            "seen_drug_mask",
            torch.ones(self.features1.num_embeddings, dtype=torch.float32)
        )

        # gating to blend transferred-global & self embedding
        self.gate = nn.Linear(2 * dim, dim)
        self.sigmoid = nn.Sigmoid()

        # -------------------------
        # MSKT components
        # -------------------------
        self.use_mskt = True
        self.mskt = MSKTNeighborFinder(
            modality_feats={
                "pubchem": self._feat_pub,
                "morgan": self._feat_morgan,
                "alignn": self._feat_alignn,
                "mol": self._feat_mol,
            },
            topk=mskt_topk,
            tau=mskt_tau,
        )
        # learnable modality logits (used for neighbor weighting)
        self.mskt_modality_logits = nn.Parameter(torch.zeros(4))

    def set_seen_drugs(self, seen_ids, topk: int = None):
        """
        Build MSKT neighbor cache and ID embedding mask using drugs
        that appear in the training set.

        seen_ids: list/np array of int drug ids
        topk: override top-k
        """
        seen_ids = [int(x) for x in seen_ids]

        # 1) Keep the original MSKT logic
        if topk is not None:
            self.mskt.topk = int(topk)
        self.mskt.build_cache(seen_ids)

        # 2) Build ID embedding mask
        # seen drug = 1, unseen drug = 0
        mask = torch.zeros(
            self.seen_drug_mask.shape,
            dtype=torch.float32,
            device=self.seen_drug_mask.device
        )

        seen_ids_tensor = torch.as_tensor(
            seen_ids,
            dtype=torch.long,
            device=self.seen_drug_mask.device
        )

        # Avoid out-of-range drug ids
        seen_ids_tensor = seen_ids_tensor[
            (seen_ids_tensor >= 0) & (seen_ids_tensor < mask.numel())
        ]

        mask[seen_ids_tensor] = 1.0
        self.seen_drug_mask.copy_(mask)

        print(f"[ID-MASK] seen drugs = {int(mask.sum().item())} / {mask.numel()}")

    def set_train_labels(self, train_labels: torch.Tensor):
        """Set training labels for adaptive mixup."""
        self.adaptive_mixup.set_class_freq(train_labels)

    def MLP(self, vectors, layer):
        for i in range(layer):
            vectors = self.mlp[i](vectors)
        return vectors

    def _mskt_transfer(self, drug_ids: torch.Tensor, agg_emb: torch.Tensor):
        """Return (transferred embedding, confidence) for each drug id."""
        if (not self.use_mskt) or (self.mskt.neighbor_ids is None):
            conf = torch.ones(drug_ids.shape[0], dtype=agg_emb.dtype, device=agg_emb.device)
            return agg_emb[drug_ids.long()], conf

        neigh_ids = self.mskt.get_neighbors(drug_ids)
        neigh_emb = agg_emb[neigh_ids]
        alpha, conf = self.mskt.compute_neighbor_stats(drug_ids, neigh_ids, self.mskt_modality_logits)
        out = (alpha.unsqueeze(-1) * neigh_emb).sum(dim=1)
        return out, conf

    def _sim_transfer(self, drug_ids: torch.Tensor, simdrug_ids: torch.Tensor, agg_emb: torch.Tensor):
        if simdrug_ids is None:
            conf = torch.ones(drug_ids.shape[0], dtype=agg_emb.dtype, device=agg_emb.device)
            return agg_emb[drug_ids.long()], conf
        simdrug_ids = simdrug_ids.long()
        sim_emb = agg_emb[simdrug_ids]
        sim_conf = self.mskt.compute_pair_similarity(drug_ids, simdrug_ids, self.mskt_modality_logits)
        return sim_emb, sim_conf

    def _merge_transfers(self, mskt_emb: torch.Tensor, mskt_conf: torch.Tensor, sim_emb: torch.Tensor, sim_conf: torch.Tensor):
        w1 = mskt_conf.unsqueeze(1)
        w2 = sim_conf.unsqueeze(1)
        merged = (w1 * mskt_emb + w2 * sim_emb) / (w1 + w2 + 1e-6)
        merged_conf = torch.maximum(mskt_conf, sim_conf)
        return merged, merged_conf

    def forward(self, drug1s, drug2s, graph, simdrug1s=None, simdrug2s=None, labels=None, return_contrastive=False):
        # base embedding + projected multi-modal features
        base_ent = self.features1.weight
        modal_proj = self.fc1(self.features)

        # Only seen drugs use ID embeddings.
        # For unseen drugs, the ID embedding is masked to zero.
        id_mask = self.seen_drug_mask.to(
            device=base_ent.device,
            dtype=base_ent.dtype
        ).unsqueeze(1)

        en_emb1 = modal_proj + id_mask * base_ent

        # compute global aggregated embeddings ONCE
        agg_emb = self.gnn.aggragate_emb(graph, en_emb1)

        # Transfer for global view: MSKT Top-K + provided similar-drug bridge
        drug1_mskt_emb, conf1_mskt = self._mskt_transfer(drug1s, agg_emb)
        drug2_mskt_emb, conf2_mskt = self._mskt_transfer(drug2s, agg_emb)
        drug1_sim_emb, conf1_sim = self._sim_transfer(drug1s, simdrug1s, agg_emb)
        drug2_sim_emb, conf2_sim = self._sim_transfer(drug2s, simdrug2s, agg_emb)
        drug1_global_emb, conf1 = self._merge_transfers(drug1_mskt_emb, conf1_mskt, drug1_sim_emb, conf1_sim)
        drug2_global_emb, conf2 = self._merge_transfers(drug2_mskt_emb, conf2_mskt, drug2_sim_emb, conf2_sim)

        # self embeddings
        drug1_emb = en_emb1[drug1s.long()]
        drug2_emb = en_emb1[drug2s.long()]

        # gated blend (keep original form)
        combined1 = torch.cat((drug1_global_emb, drug1_emb), dim=1)
        combined2 = torch.cat((drug2_global_emb, drug2_emb), dim=1)
        gate_weight1 = self.sigmoid(self.gate(combined1))
        gate_weight2 = self.sigmoid(self.gate(combined2))

        drug1_global_emb = drug1_emb + (1.0 - gate_weight1) * drug1_global_emb
        drug2_global_emb = drug2_emb + (1.0 - gate_weight2) * drug2_global_emb

        globalemb = torch.cat((drug1_global_emb, drug2_global_emb), dim=1)
        globalemb = self.bn1(globalemb)

        # Enhanced interaction module
        enhanced_inter = self.enhanced_interaction(drug1_global_emb, drug2_global_emb)

        interemb = self.inter.generate_fusion_feature(drug1_global_emb, drug2_global_emb)
        interemb = self.bn2(interemb)

        # Combine original and enhanced interaction
        interemb = interemb + 0.3 * enhanced_inter

        pair_warm = torch.sqrt((conf1.detach().clamp(min=1e-6) * conf2.detach().clamp(min=1e-6))).unsqueeze(1)

        if self.use_view_gating:
            h_ind = torch.cat((drug1_emb, drug2_emb), dim=1)
            scale_g, scale_i, scale_l = self.view_gate(globalemb, h_ind, interemb, pair_warm=pair_warm)
            all_feat = torch.cat((scale_g * globalemb, scale_i * drug1_emb, scale_i * drug2_emb, scale_l * interemb), 1)
        else:
            all_feat = torch.cat((globalemb, drug1_emb, drug2_emb, interemb), 1)

        # Apply adaptive mixup during training
        if self.training and labels is not None:
            all_feat, mixed_labels, lam = self.adaptive_mixup(all_feat, labels, training=True)
        else:
            mixed_labels = None
            lam = None

        out = self.MLP(all_feat, 3)

        pair_feat = torch.cat((drug1_emb * drug2_emb, torch.abs(drug1_emb - drug2_emb), globalemb, interemb), dim=1)
        out = out + self.warm_pair_expert(pair_feat, pair_warm)

        # Compute contrastive loss if requested
        contrastive_loss = None
        if return_contrastive and labels is not None and self.training:
            # Use pair embeddings for contrastive learning
            pair_emb = F.normalize(all_feat, dim=1)
            contrastive_loss = self.contrastive_loss(pair_emb, labels)

        if return_contrastive:
            return out, en_emb1, contrastive_loss, mixed_labels, lam
        return out, en_emb1
