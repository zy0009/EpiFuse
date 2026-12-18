"""Adaptive gated dual-graph encoder for EpiFormer ablation experiments."""

import math
from functools import partial

import torch
import torch.nn as nn

from model.encoder import EpiformerBlock, EpiformerEncoder, get_activation


class ResidueChannelGate(nn.Module):
    """Predict a bounded gate for every residue and feature channel."""

    def __init__(self, residue_dim, hidden_dim, initial_value=0.05, activation="silu"):
        super().__init__()
        if not 0.0 < initial_value < 1.0:
            raise ValueError("gate_initial_value must be strictly between 0 and 1")

        self.gate_network = nn.Sequential(
            nn.Linear(3 * residue_dim, hidden_dim),
            get_activation(activation),
            nn.Linear(hidden_dim, residue_dim),
        )

        output_layer = self.gate_network[-1]
        nn.init.zeros_(output_layer.weight)
        initial_logit = math.log(initial_value / (1.0 - initial_value))
        nn.init.constant_(output_layer.bias, initial_logit)

    def forward(self, base, geometric_update, interaction_update):
        gate_input = torch.cat([base, geometric_update, interaction_update], dim=-1)
        return torch.sigmoid(self.gate_network(gate_input))


class AdaptiveGatedEpiformerBlock(EpiformerBlock):
    """Parallel geometric/cross-chain reasoning with residue-channel gates."""

    def __init__(
        self,
        *args,
        gate_hidden_dim=128,
        gate_initial_value=0.05,
        use_adaptive_interaction_gates=True,
        activation="silu",
        **kwargs,
    ):
        super().__init__(*args, activation=activation, **kwargs)
        residue_dim = int(kwargs.get("residue_dim", args[0] if args else 128))

        # The base block uses two unconstrained scalar residual scales. This
        # variant replaces them with bounded, input-dependent gates.
        del self.ag_alpha
        del self.ab_alpha
        self.ag_gate = ResidueChannelGate(
            residue_dim, gate_hidden_dim, gate_initial_value, activation
        )
        self.ab_gate = ResidueChannelGate(
            residue_dim, gate_hidden_dim, gate_initial_value, activation
        )
        self.use_adaptive_interaction_gates = bool(use_adaptive_interaction_gates)
        self.last_ag_gate_mean = None
        self.last_ab_gate_mean = None

    def forward(self, ag_hetero_data, ab_hetero_data, ag_features, ab_features):
        if self.use_layer_norm:
            ag_input = self.ln_ag_pre(ag_features)
            ab_input = self.ln_ab_pre(ab_features)
        else:
            ag_input = ag_features
            ab_input = ab_features

        ag_hetero_data["ag_res"].x = ag_input
        ab_hetero_data["ab_res"].x = ab_input

        ag_batch = ag_hetero_data["ag_res"].batch
        ab_batch = ab_hetero_data["ab_res"].batch
        ag_to_ab_mask = self.create_batch_attention_mask(ag_batch, ab_batch)
        ab_to_ag_mask = ag_to_ab_mask.transpose(0, 1)

        # Both branches consume the same pre-normalized state. Their results
        # are fused only after independent geometric and interaction updates.
        ag_resmp_out, _ = self.ag_resmp(ag_hetero_data, "ag_res")
        ab_resmp_out, _ = self.ab_resmp(ab_hetero_data, "ab_res")

        ag_batched = ag_input.unsqueeze(0)
        ab_batched = ab_input.unsqueeze(0)

        if self.cross_attn_mode == "none":
            ag_attn_out = ag_input
            ab_attn_out = ab_input
        else:
            if self.cross_attn_mode in ("bidirectional", "ag_only"):
                ag_cross = self.ag_cross_attn(
                    ag_batched, ab_batched, ag_to_ab_mask
                ).squeeze(0)
                ag_attn_out = ag_input + self.dropout(ag_cross)
            else:
                ag_attn_out = ag_input

            if self.cross_attn_mode in ("bidirectional", "ab_only"):
                ab_cross = self.ab_cross_attn(
                    ab_batched, ag_batched, ab_to_ag_mask
                ).squeeze(0)
                ab_attn_out = ab_input + self.dropout(ab_cross)
            else:
                ab_attn_out = ab_input

        if self.use_layer_norm:
            ag_attn_out = self.ln_ag_attn_post(ag_attn_out)
            ab_attn_out = self.ln_ab_attn_post(ab_attn_out)

        ag_final = ag_attn_out + self.dropout(self.ag_ffn(ag_attn_out))
        ab_final = ab_attn_out + self.dropout(self.ab_ffn(ab_attn_out))

        if self.use_layer_norm:
            ag_final = self.ln_ag_ffn_post(ag_final)
            ab_final = self.ln_ab_ffn_post(ab_final)

        ag_interaction_update = ag_final - ag_input
        ab_interaction_update = ab_final - ab_input
        if self.use_adaptive_interaction_gates:
            ag_gate = self.ag_gate(ag_input, ag_resmp_out, ag_interaction_update)
            ab_gate = self.ab_gate(ab_input, ab_resmp_out, ab_interaction_update)
            self.last_ag_gate_mean = ag_gate.detach().mean()
            self.last_ab_gate_mean = ab_gate.detach().mean()
        else:
            ag_gate = torch.ones_like(ag_interaction_update)
            ab_gate = torch.ones_like(ab_interaction_update)
            self.last_ag_gate_mean = None
            self.last_ab_gate_mean = None

        ag_out = ag_input + ag_resmp_out + ag_gate * ag_interaction_update
        ab_out = ab_input + ab_resmp_out + ab_gate * ab_interaction_update
        return ag_out, ab_out


class GatedDualGraphEncoder(EpiformerEncoder):
    """EpiFormer encoder using adaptive gated co-reasoning blocks."""

    def __init__(
        self,
        *args,
        gate_hidden_dim=128,
        gate_initial_value=0.05,
        use_adaptive_interaction_gates=True,
        **kwargs,
    ):
        block_factory = partial(
            AdaptiveGatedEpiformerBlock,
            gate_hidden_dim=gate_hidden_dim,
            gate_initial_value=gate_initial_value,
            use_adaptive_interaction_gates=use_adaptive_interaction_gates,
        )
        super().__init__(*args, block_factory=block_factory, **kwargs)

    def gate_statistics(self):
        """Return detached mean gates for monitoring and interpretation."""
        stats = {}
        for index, block in enumerate(self.epiformer_blocks):
            if block.last_ag_gate_mean is not None:
                stats[f"gate_ag_layer_{index + 1}"] = block.last_ag_gate_mean
            if block.last_ab_gate_mean is not None:
                stats[f"gate_ab_layer_{index + 1}"] = block.last_ab_gate_mean
        return stats
