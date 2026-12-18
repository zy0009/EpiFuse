"""EpiFuse ablation without decoder cross-chain attention."""

import torch
from torch import nn

from model.epifuse_relation_routing import EpiFuseRelationRoutingAttentionModel


class ZeroCrossAttention(nn.Module):
    """Remove only the cross-chain update inside a decoder layer."""

    def forward(self, query, key, value, mask=None):
        return torch.zeros_like(query)


class EpiFuseNoDecoderCrossModel(EpiFuseRelationRoutingAttentionModel):
    """Keep encoder and pair scoring while ablating decoder attention."""

    def __init__(self, cfg):
        super().__init__(cfg)
        if self.decoder.decoder_type != "cross_attention":
            raise ValueError("decoder cross-attention ablation requires cross_attention decoder")
        if not self.decoder.layers:
            raise ValueError("decoder cross-attention ablation requires decoder layers")
        for layer in self.decoder.layers:
            layer.ag_cross_attn = ZeroCrossAttention()
            layer.ab_cross_attn = ZeroCrossAttention()
