"""Pooling and antigen-only controls for the current surface-free EpiFuse."""

import torch
from torch import nn
from torch_geometric.data import HeteroData
from omegaconf import OmegaConf

from model.epifuse_relation_routing import EpiFuseRelationRoutingAttentionModel


class EpiFuseMaxPoolingModel(EpiFuseRelationRoutingAttentionModel):
    """Replace learned LogSumExp with max pooling, including after refinement."""

    def __init__(self, cfg):
        if str(cfg.model.decoder.sampling_strat) != "max_row":
            raise ValueError("This ablation requires sampling_strat=max_row")
        initialization = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        initialization.model.decoder.sampling_strat = "learned_logsumexp"
        super().__init__(initialization)
        self.decoder.sampling_strat = "max_row"
        del self.decoder.log_pooling_temperature

    def _refine_interaction_outputs(
        self, outputs, antigen_positions, antibody_positions,
        antigen_embeddings=None, antibody_embeddings=None,
    ):
        if self.consistency_mode == "off" or self.consistency_alpha == 0.0:
            return outputs
        scores = outputs["interaction_matrix"].squeeze(0)
        support = scores
        if self.consistency_mode in {"ag", "both"}:
            support = self._neighbor_average(support, antigen_positions, axis=0)
        if self.consistency_mode in {"ab", "both"}:
            support = self._neighbor_average(support, antibody_positions, axis=1)
        refined = torch.lerp(scores, support, self.consistency_alpha).unsqueeze(0)
        epitope, paratope = self.decoder._compute_residue_probabilities(
            torch.sigmoid(refined)
        )
        outputs.update(
            interaction_matrix=refined,
            epitope_prob=epitope.squeeze(0),
            paratope_prob=paratope.squeeze(0),
        )
        return outputs


class AntigenOnlyBlock(nn.Module):
    """Keep the antigen update of an encoder block with cross attention absent."""

    def __init__(self, block):
        super().__init__()
        self.use_layer_norm = block.use_layer_norm
        self.use_adaptive_interaction_gates = block.use_adaptive_interaction_gates
        for name in (
            "ag_resmp", "ag_ffn", "ag_gate", "dropout",
            "ln_ag_pre", "ln_ag_attn_post", "ln_ag_ffn_post",
        ):
            if hasattr(block, name):
                setattr(self, name, getattr(block, name))

    def forward(self, graph, features):
        value = self.ln_ag_pre(features) if self.use_layer_norm else features
        graph["ag_res"].x = value
        geometry, _ = self.ag_resmp(graph, "ag_res")
        context = self.ln_ag_attn_post(value) if self.use_layer_norm else value
        context = context + self.dropout(self.ag_ffn(context))
        if self.use_layer_norm:
            context = self.ln_ag_ffn_post(context)
        update = context - value
        gate = (
            self.ag_gate(value, geometry, update)
            if self.use_adaptive_interaction_gates else torch.ones_like(update)
        )
        return value + geometry + gate * update


class EpiFuseAntigenOnlyModel(nn.Module):
    """Five antigen blocks and routing, with no antibody or pair modules."""

    def __init__(self, cfg):
        super().__init__()
        if bool(cfg.model.epiformer.use_plm):
            raise ValueError("The antigen-only control uses the same 105D input")
        if bool(cfg.model.epiformer.surface_patch.enabled):
            raise ValueError("The antigen-only control requires surface disabled")
        if str(cfg.loss.node_prediction.task) != "epi_only":
            raise ValueError("Antigen-only training requires epi_only supervision")
        for task in ("edge_prediction", "auxiliary_distance", "contrastive", "walle"):
            if bool(getattr(cfg.loss, task).enabled):
                raise ValueError(f"Antigen-only training must disable {task}")
        # Construct the baseline first so all retained antigen weights have
        # the same initialization as the paired full model for a given seed.
        baseline = EpiFuseRelationRoutingAttentionModel(cfg)
        self.ag_feature_fusion = baseline.epiformer_encoder.ag_feature_fusion
        self.blocks = nn.ModuleList(
            AntigenOnlyBlock(block)
            for block in baseline.epiformer_encoder.epiformer_blocks
        )
        self.final_ln_ag = baseline.epiformer_encoder.final_ln_ag
        self.epitope_head = nn.Linear(int(cfg.model.epiformer.residue_dim), 1)
        self.epi_threshold = float(cfg.model.epi_threshold)

    def forward(self, hetero_data):
        # Only antigen nodes and antigen-internal edges are ever accessed.
        graph = HeteroData()
        graph["ag_res"].pos = hetero_data["ag_res"].pos.clone()
        for relation in range(4):
            edge_type = ("ag_res", f"r{relation}", "ag_res")
            if edge_type in hetero_data.edge_types:
                graph[edge_type].edge_index = hetero_data[edge_type].edge_index
                graph[edge_type].edge_attr = hetero_data[edge_type].edge_attr
        features = self.ag_feature_fusion(hetero_data["ag_res"].x)
        for block in self.blocks:
            features = block(graph, features)
        features = self.final_ln_ag(features)
        probability = torch.sigmoid(self.epitope_head(features)).squeeze(-1)
        return {
            "epitope_prob": probability,
            "epitope_pred": (probability > self.epi_threshold).float(),
            "ag_embed": features,
        }
