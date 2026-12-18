"""Antibody-conditioned routing of antigen residue-graph relations."""

import torch
from torch import nn
from torch_scatter import scatter_add

from model.epifuse_contact_consistency import EpiFuseContactConsistencyModel
from model.res_mp import MultiRelationalEGNNLayer, ResMP


class RoutedRelationLayer(MultiRelationalEGNNLayer):
    """Route the existing relation messages without changing their encoders."""

    def __init__(self, base_layer):
        nn.Module.__init__(self)
        for name in (
            "node_dim", "edge_dim", "hidden_dim", "num_relations", "residual",
            "normalize", "coords_agg", "tanh", "update_coords", "epsilon",
            "rbf_width",
        ):
            setattr(self, name, getattr(base_layer, name))
        self.message_mlps = base_layer.message_mlps
        self.coord_mlps = base_layer.coord_mlps
        self.node_mlp = base_layer.node_mlp
        self.rbf_centers = base_layer.rbf_centers

        self.route_score = nn.Linear(self.node_dim + self.hidden_dim, 1)
        self.relation_bias = nn.Parameter(torch.zeros(self.num_relations))
        nn.init.zeros_(self.route_score.weight)
        nn.init.zeros_(self.route_score.bias)
        self.last_relation_weights = None

    def _route_input(self, h, messages, degrees):
        mean_messages = messages / degrees.clamp_min(1.0).unsqueeze(-1)
        return torch.cat(
            [h[:, None, :].expand(-1, self.num_relations, -1), mean_messages],
            dim=-1,
        )

    def forward(self, h, x, hetero_data, node_type):
        num_nodes = h.size(0)
        relation_messages = []
        relation_degrees = []
        coord_updates = torch.zeros_like(x)

        for rel in range(self.num_relations):
            edge_type = (node_type, f"r{rel}", node_type)
            if edge_type not in hetero_data.edge_types:
                relation_messages.append(h.new_zeros(num_nodes, self.hidden_dim))
                relation_degrees.append(h.new_zeros(num_nodes))
                continue
            edge_index = hetero_data[edge_type].edge_index
            if edge_index.size(1) == 0:
                relation_messages.append(h.new_zeros(num_nodes, self.hidden_dim))
                relation_degrees.append(h.new_zeros(num_nodes))
                continue

            row, col = edge_index
            coord_diff = x[row] - x[col]
            distances = torch.norm(coord_diff, dim=1, keepdim=True)
            if self.normalize:
                coord_diff = coord_diff / (distances + self.epsilon)
            rbf_dist = self.compute_rbf(distances.squeeze())
            if rbf_dist.dim() == 1:
                rbf_dist = rbf_dist.unsqueeze(0)
            message_input = torch.cat(
                [h[row], h[col], hetero_data[edge_type].edge_attr, rbf_dist], dim=1
            )
            messages = self.message_mlps[str(rel)](message_input)
            relation_messages.append(scatter_add(messages, col, dim=0, dim_size=num_nodes))
            degree = scatter_add(
                h.new_ones(col.numel()), col, dim=0, dim_size=num_nodes
            )
            relation_degrees.append(degree)

            if self.update_coords:
                coord_update = coord_diff * self.coord_mlps[str(rel)](messages)
                if self.coords_agg == "mean":
                    coord_update = coord_update / (degree[col, None] + self.epsilon)
                coord_updates += scatter_add(
                    coord_update, col, dim=0, dim_size=num_nodes
                )

        messages = torch.stack(relation_messages, dim=1)
        degrees = torch.stack(relation_degrees, dim=1)
        active = degrees > 0
        route_logits = self._route_logits(h, messages, degrees)
        route_logits = route_logits.masked_fill(~active, -1e9)
        weights = torch.softmax(route_logits, dim=1)
        # Uniform logits reproduce the original sum, even when relations are absent.
        total_messages = (
            weights.unsqueeze(-1) * messages
        ).sum(dim=1) * active.sum(dim=1, keepdim=True)
        self.last_relation_weights = weights.detach().mean(dim=0)

        h_new = self.node_mlp(torch.cat([h, total_messages], dim=1))
        if self.residual:
            h_new = h + h_new
        x_new = x + coord_updates if self.update_coords else x
        return h_new, x_new

    def _route_logits(self, h, messages, degrees):
        route_input = self._route_input(h, messages, degrees)
        return self.route_score(route_input).squeeze(-1) + self.relation_bias


class InteractionRoutedRelationLayer(RoutedRelationLayer):
    """Compare each relation message directly with its antigen residue state."""

    def __init__(self, base_layer):
        super().__init__(base_layer)
        if self.node_dim != self.hidden_dim:
            raise ValueError("interaction routing requires equal node and hidden dimensions")

    def _route_input(self, h, messages, degrees):
        mean_messages = messages / degrees.clamp_min(1.0).unsqueeze(-1)
        return torch.cat(
            [h[:, None, :] * mean_messages, mean_messages], dim=-1
        )


class AttentionRoutedRelationLayer(RoutedRelationLayer):
    """Score relation summaries with residue-query/message-key attention."""

    def __init__(self, base_layer, attention_dim=16):
        super().__init__(base_layer)
        del self.route_score
        self.query = nn.Linear(self.node_dim, attention_dim, bias=False)
        self.key = nn.Linear(self.hidden_dim, attention_dim, bias=False)
        nn.init.zeros_(self.key.weight)
        self.attention_scale = attention_dim ** -0.5

    def _route_logits(self, h, messages, degrees):
        mean_messages = messages / degrees.clamp_min(1.0).unsqueeze(-1)
        query = self.query(h)
        keys = self.key(mean_messages)
        return (query[:, None, :] * keys).sum(dim=-1) * self.attention_scale + self.relation_bias


class EpiFuseRelationRoutingModel(EpiFuseContactConsistencyModel):
    """Route antigen relations after antibody information reaches the antigen."""

    def __init__(self, cfg):
        super().__init__(cfg)
        blocks = self.epiformer_encoder.epiformer_blocks
        if len(blocks) < 2:
            raise ValueError("relation routing requires at least two encoder blocks")
        for block in blocks[1:]:
            if not isinstance(block.ag_resmp, ResMP):
                raise ValueError("relation routing requires antigen EGNN message passing")
            with torch.random.fork_rng(devices=[]):
                block.ag_resmp.layers[0] = RoutedRelationLayer(block.ag_resmp.layers[0])

    def routing_statistics(self):
        return {
            f"antigen_relation_weights_layer_{index + 1}":
                block.ag_resmp.layers[0].last_relation_weights
            for index, block in enumerate(self.epiformer_encoder.epiformer_blocks)
            if isinstance(block.ag_resmp.layers[0], RoutedRelationLayer)
            and block.ag_resmp.layers[0].last_relation_weights is not None
        }


class EpiFuseRelationRoutingInteractionModel(EpiFuseRelationRoutingModel):
    """Route antigen relation messages using residue-message agreement."""

    def __init__(self, cfg):
        super().__init__(cfg)
        for block in self.epiformer_encoder.epiformer_blocks[1:]:
            with torch.random.fork_rng(devices=[]):
                block.ag_resmp.layers[0] = InteractionRoutedRelationLayer(
                    block.ag_resmp.layers[0]
                )


class EpiFuseRelationRoutingAttentionModel(EpiFuseRelationRoutingModel):
    """Route antigen relations with lightweight query-key attention."""

    def __init__(self, cfg):
        super().__init__(cfg)
        for block in self.epiformer_encoder.epiformer_blocks[1:]:
            with torch.random.fork_rng(devices=[]):
                block.ag_resmp.layers[0] = AttentionRoutedRelationLayer(
                    block.ag_resmp.layers[0]
                )
