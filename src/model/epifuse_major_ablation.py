"""Large-block ablations of the surface-free EpiFuse model."""

import torch
from torch import nn

from model.epifuse_relation_routing import EpiFuseRelationRoutingAttentionModel


class NoMessagePassing(nn.Module):
    """Keep residue embeddings unchanged at the chain-internal update site."""

    def forward(self, hetero_data, node_type):
        return torch.zeros_like(hetero_data[node_type].x), hetero_data[node_type].pos


class DirectResidueDecoder(nn.Module):
    """Predict nodes from antibody-conditioned encoder states without pair logits."""

    predict_distances = False

    def __init__(self, residue_dim):
        super().__init__()
        self.epitope_head = nn.Linear(residue_dim, 1)
        self.paratope_head = nn.Linear(residue_dim, 1)

    def forward(self, antigen, antibody):
        return {
            "interaction_matrix": antigen.new_zeros(
                antigen.size(0), antigen.size(1), antibody.size(1)
            ),
            "epitope_prob": torch.sigmoid(self.epitope_head(antigen)).squeeze(-1),
            "paratope_prob": torch.sigmoid(self.paratope_head(antibody)).squeeze(-1),
        }


class EpiFuseNoEGNNModel(EpiFuseRelationRoutingAttentionModel):
    """Remove both chains' EGNN updates; relation routing has no messages."""

    def __init__(self, cfg):
        super().__init__(cfg)
        for block in self.epiformer_encoder.epiformer_blocks:
            block.ag_resmp = NoMessagePassing()
            block.ab_resmp = NoMessagePassing()


class EpiFuseDirectNodeModel(EpiFuseRelationRoutingAttentionModel):
    """Replace pair-contact decoding and pooling with direct residue heads."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.decoder = DirectResidueDecoder(int(cfg.model.epiformer.residue_dim))

    def _refine_interaction_outputs(
        self, outputs, antigen_positions, antibody_positions,
        antigen_embeddings=None, antibody_embeddings=None,
    ):
        return outputs
