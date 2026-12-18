"""Surface-patch refinement for residue-only antigen graphs.

This module adapts SurfBind's point/patch/coarse-to-fine hierarchy to the
surface-residue graphs available in this repository.  The input points are
surface-residue C-alpha coordinates, not a solvent-excluded molecular mesh.
All geometric descriptors are rigid-transform invariant.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _activation(name: str) -> nn.Module:
    activations = {
        "relu": nn.ReLU(),
        "gelu": nn.GELU(),
        "silu": nn.SiLU(),
        "swish": nn.SiLU(),
    }
    return activations.get(name.lower(), nn.SiLU())


class StableMultiheadCrossAttention(nn.Module):
    """Float32 cross-attention with checkpoint-compatible MHA parameters."""

    def __init__(self, dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError("attention dimension must be divisible by n_heads")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5

        # Match nn.MultiheadAttention state-dict names and shapes so existing
        # surface checkpoints remain loadable.
        self.in_proj_weight = nn.Parameter(torch.empty(dim * 3, dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(dim * 3))
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def _reshape_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, length, _ = tensor.shape
        return tensor.view(
            batch_size, length, self.n_heads, self.head_dim
        ).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        q_weight, k_weight, v_weight = self.in_proj_weight.chunk(3, dim=0)
        q_bias, k_bias, v_bias = self.in_proj_bias.chunk(3, dim=0)
        q = self._reshape_heads(F.linear(query, q_weight, q_bias))
        k = self._reshape_heads(F.linear(key, k_weight, k_bias))
        v = self._reshape_heads(F.linear(value, v_weight, v_bias))

        # Explicit float32 softmax avoids the fused CUDA SDPA backward path.
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        scores = scores - scores.amax(dim=-1, keepdim=True).detach()
        weights = torch.softmax(scores, dim=-1).to(v.dtype)
        context = torch.matmul(self.dropout(weights), v)
        context = context.transpose(1, 2).contiguous().view(
            query.size(0), query.size(1), self.dim
        )
        output = self.out_proj(context)
        returned_weights = weights.mean(dim=1) if need_weights else None
        return output, returned_weights


class GeometricPatchAttention(nn.Module):
    """Patch self-attention with an invariant RBF distance bias."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        num_rbf: int,
        max_distance: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError("surface patch dimension must be divisible by n_heads")

        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        self.rbf_bias = nn.Linear(num_rbf, n_heads, bias=False)
        self.dropout = nn.Dropout(dropout)

        centers = torch.linspace(0.0, max_distance, num_rbf)
        self.register_buffer("rbf_centers", centers)
        spacing = max(max_distance / max(num_rbf - 1, 1), 1e-3)
        self.rbf_gamma = 1.0 / (spacing * spacing)

    def forward(self, features: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        num_patches, dim = features.shape
        q, k, v = self.qkv(features).chunk(3, dim=-1)
        q = q.view(num_patches, self.n_heads, self.head_dim).transpose(0, 1)
        k = k.view(num_patches, self.n_heads, self.head_dim).transpose(0, 1)
        v = v.view(num_patches, self.n_heads, self.head_dim).transpose(0, 1)

        distances = torch.cdist(positions.float(), positions.float()).to(features.dtype)
        rbf = torch.exp(
            -self.rbf_gamma
            * (distances.unsqueeze(-1) - self.rbf_centers.to(features.dtype)) ** 2
        )
        geometric_bias = self.rbf_bias(rbf).permute(2, 0, 1)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        weights = F.softmax(scores + geometric_bias, dim=-1)
        attended = torch.matmul(self.dropout(weights), v)
        attended = attended.transpose(0, 1).contiguous().view(num_patches, dim)
        return self.out_proj(attended)


class GeometricPatchBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        num_rbf: int,
        max_distance: float,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = GeometricPatchAttention(
            dim=dim,
            n_heads=n_heads,
            num_rbf=num_rbf,
            max_distance=max_distance,
            dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            _activation(activation),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        features = features + self.dropout(
            self.attention(self.norm1(features), positions)
        )
        return features + self.dropout(self.ffn(self.norm2(features)))


class SurfacePatchRefiner(nn.Module):
    """Encode sparse surface-residue points and condition them on the antibody."""

    # Residue order used by data/construct_res_graphs_tensor.py.
    _HYDROPATHY = [
        1.8, -4.5, -3.5, -3.5, 2.5, -3.5, -3.5, -0.4, -3.2, 4.5,
        3.8, -3.9, 1.9, 2.8, -1.6, -0.8, -0.7, -0.9, -1.3, 4.2,
    ]
    _CHARGE = [
        0.0, 1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.1, 0.0,
        0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    _DONOR = [
        0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0,
    ]
    _ACCEPTOR = [
        0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0,
    ]

    def __init__(
        self,
        residue_dim: int,
        surface_dim: int = 128,
        n_heads: int = 8,
        num_layers: int = 2,
        point_neighbors: int = 12,
        patch_neighbors: int = 25,
        interpolation_neighbors: int = 3,
        downsample_ratio: float = 0.1,
        min_patches: int = 4,
        max_patches: int = 64,
        num_rbf: int = 16,
        max_distance: float = 32.0,
        dropout: float = 0.1,
        activation: str = "silu",
        use_chemical_features: bool = True,
        use_binder_attention: bool = True,
        binder_residual_scale: float = 0.1,
        surface_residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if not 0.0 < downsample_ratio <= 1.0:
            raise ValueError("surface downsample_ratio must be in (0, 1]")
        if surface_dim % n_heads != 0:
            raise ValueError("surface_dim must be divisible by surface n_heads")

        self.point_neighbors = max(1, int(point_neighbors))
        self.patch_neighbors = max(1, int(patch_neighbors))
        self.interpolation_neighbors = max(1, int(interpolation_neighbors))
        self.downsample_ratio = float(downsample_ratio)
        self.min_patches = max(1, int(min_patches))
        self.max_patches = max(self.min_patches, int(max_patches))
        self.use_chemical_features = bool(use_chemical_features)
        self.use_binder_attention = bool(use_binder_attention)
        self.binder_residual_scale = float(binder_residual_scale)
        self.surface_residual_scale = float(surface_residual_scale)

        self.register_buffer("hydropathy", torch.tensor(self._HYDROPATHY) / 4.5)
        self.register_buffer("charge", torch.tensor(self._CHARGE))
        self.register_buffer("donor", torch.tensor(self._DONOR))
        self.register_buffer("acceptor", torch.tensor(self._ACCEPTOR))

        # 20 residue identities + 4 chemical values + 8 local shape statistics.
        self.point_encoder = nn.Sequential(
            nn.Linear(32, surface_dim),
            nn.LayerNorm(surface_dim),
            _activation(activation),
            nn.Dropout(dropout),
            nn.Linear(surface_dim, surface_dim),
        )
        self.patch_encoder = nn.Sequential(
            nn.Linear(surface_dim * 3, surface_dim),
            nn.LayerNorm(surface_dim),
            _activation(activation),
        )
        self.patch_blocks = nn.ModuleList(
            [
                GeometricPatchBlock(
                    dim=surface_dim,
                    n_heads=n_heads,
                    num_rbf=num_rbf,
                    max_distance=max_distance,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(num_layers)
            ]
        )
        self.binder_attention = StableMultiheadCrossAttention(
            dim=surface_dim,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.binder_projection = nn.Linear(residue_dim, surface_dim)
        self.binder_query_norm = nn.LayerNorm(surface_dim)
        self.binder_token_norm = nn.LayerNorm(surface_dim)
        self.binder_norm = nn.LayerNorm(surface_dim)
        self.fine_projection = nn.Sequential(
            nn.Linear(surface_dim * 2, surface_dim),
            nn.LayerNorm(surface_dim),
            _activation(activation),
            nn.Dropout(dropout),
            nn.Linear(surface_dim, surface_dim),
        )
        self.residue_fusion = nn.Sequential(
            nn.Linear(residue_dim + surface_dim, residue_dim),
            nn.LayerNorm(residue_dim),
            _activation(activation),
        )

        # These heads provide SurfBind-style fine and coarse auxiliary targets.
        self.residue_head = nn.Linear(surface_dim, 1)
        self.patch_head = nn.Linear(surface_dim, 1)

    def _chemical_features(self, residue_one_hot: torch.Tensor) -> torch.Tensor:
        tables = torch.stack(
            [self.hydropathy, self.charge, self.donor, self.acceptor], dim=-1
        ).to(dtype=residue_one_hot.dtype)
        return torch.matmul(residue_one_hot, tables)

    def _local_geometry(self, positions: torch.Tensor) -> torch.Tensor:
        """Return invariant covariance-shape and distance statistics."""
        num_points = positions.size(0)
        if num_points <= 1:
            return positions.new_zeros((num_points, 8))

        distances = torch.cdist(positions.float(), positions.float())
        k = min(self.point_neighbors, num_points - 1)
        distances = distances.masked_fill(
            torch.eye(num_points, device=positions.device, dtype=torch.bool),
            float("inf"),
        )
        neighbor_distances, neighbor_indices = torch.topk(
            distances, k=k, dim=-1, largest=False
        )
        neighborhoods = positions.float()[neighbor_indices]
        centered = neighborhoods - neighborhoods.mean(dim=1, keepdim=True)
        covariance = torch.matmul(centered.transpose(1, 2), centered) / float(k)
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
        eigen_sum = eigenvalues.sum(dim=-1).clamp_min(1e-6)
        largest = eigenvalues[:, 2].clamp_min(1e-6)

        shape = torch.stack(
            [
                (eigenvalues[:, 2] - eigenvalues[:, 1]) / largest,
                (eigenvalues[:, 1] - eigenvalues[:, 0]) / largest,
                eigenvalues[:, 0] / largest,
                eigenvalues[:, 0] / eigen_sum,
            ],
            dim=-1,
        )
        scaled_distances = neighbor_distances / 12.0
        distance_stats = torch.stack(
            [
                scaled_distances.mean(dim=-1),
                scaled_distances.std(dim=-1, unbiased=False),
                scaled_distances.min(dim=-1).values,
                scaled_distances.max(dim=-1).values,
            ],
            dim=-1,
        )
        return torch.cat([shape, distance_stats], dim=-1).to(positions.dtype)

    @staticmethod
    def _farthest_point_sample(positions: torch.Tensor, count: int) -> torch.Tensor:
        """Deterministic FPS initialized by the point farthest from the centroid."""
        num_points = positions.size(0)
        if count >= num_points:
            return torch.arange(num_points, device=positions.device)

        centroid = positions.mean(dim=0, keepdim=True)
        first = torch.argmax(torch.sum((positions - centroid) ** 2, dim=-1))
        selected = torch.empty(count, dtype=torch.long, device=positions.device)
        selected[0] = first
        min_distances = torch.sum((positions - positions[first]) ** 2, dim=-1)
        for index in range(1, count):
            next_point = torch.argmax(min_distances)
            selected[index] = next_point
            candidate_distances = torch.sum(
                (positions - positions[next_point]) ** 2, dim=-1
            )
            min_distances = torch.minimum(min_distances, candidate_distances)
        return selected

    def _partition_patches(
        self, positions: torch.Tensor, point_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_points = positions.size(0)
        requested = int(math.ceil(num_points * self.downsample_ratio))
        num_patches = min(
            num_points,
            self.max_patches,
            max(self.min_patches, requested),
        )
        center_indices = self._farthest_point_sample(positions, num_patches)
        center_positions = positions[center_indices]

        member_count = min(self.patch_neighbors, num_points)
        center_to_point = torch.cdist(center_positions.float(), positions.float())
        member_indices = torch.topk(
            center_to_point, k=member_count, dim=-1, largest=False
        ).indices
        member_features = point_features[member_indices]
        patch_features = self.patch_encoder(
            torch.cat(
                [
                    point_features[center_indices],
                    member_features.mean(dim=1),
                    member_features.max(dim=1).values,
                ],
                dim=-1,
            )
        )
        return center_positions, patch_features, member_indices

    def _interpolate(
        self,
        positions: torch.Tensor,
        center_positions: torch.Tensor,
        patch_features: torch.Tensor,
    ) -> torch.Tensor:
        distances = torch.cdist(positions.float(), center_positions.float())
        k = min(self.interpolation_neighbors, center_positions.size(0))
        nearest_distances, nearest_indices = torch.topk(
            distances, k=k, dim=-1, largest=False
        )
        weights = nearest_distances.clamp_min(1e-4).pow(-2)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return torch.sum(
            patch_features[nearest_indices] * weights.unsqueeze(-1), dim=1
        )

    def _refine_graph(
        self,
        positions: torch.Tensor,
        residue_features: torch.Tensor,
        antigen_embeddings: torch.Tensor,
        antibody_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        one_hot = residue_features[:, :20].to(antigen_embeddings.dtype)
        chemistry = self._chemical_features(one_hot)
        if not self.use_chemical_features:
            chemistry = torch.zeros_like(chemistry)
        # Geometry is an input descriptor, not a learnable coordinate path.
        # Detaching also avoids undefined eigendecomposition/cdist gradients on
        # locally degenerate point neighborhoods.
        with torch.no_grad():
            geometry = self._local_geometry(positions.detach()).to(antigen_embeddings.dtype)
        point_features = self.point_encoder(torch.cat([one_hot, chemistry, geometry], dim=-1))

        center_positions, patch_features, member_indices = self._partition_patches(
            positions, point_features
        )
        for block in self.patch_blocks:
            patch_features = block(patch_features, center_positions)

        if self.use_binder_attention:
            binder_tokens = self.binder_token_norm(
                self.binder_projection(antibody_embeddings)
            ).unsqueeze(0)
            binder_context, _ = self.binder_attention(
                self.binder_query_norm(patch_features).unsqueeze(0),
                binder_tokens,
                binder_tokens,
                need_weights=False,
            )
            patch_features = self.binder_norm(
                patch_features
                + self.binder_residual_scale * binder_context.squeeze(0)
            )

        interpolated = self._interpolate(positions, center_positions, patch_features)
        fine_features = self.fine_projection(
            torch.cat([point_features, interpolated], dim=-1)
        )
        surface_update = self.residue_fusion(
            torch.cat([antigen_embeddings, fine_features], dim=-1)
        )
        refined_embeddings = (
            antigen_embeddings + self.surface_residual_scale * surface_update
        )
        residue_logits = self.residue_head(fine_features).squeeze(-1)
        patch_logits = self.patch_head(patch_features).squeeze(-1)
        auxiliary = {
            "residue_logits": residue_logits,
            "patch_logits": patch_logits,
            "residue_prob": torch.sigmoid(residue_logits),
            "patch_prob": torch.sigmoid(patch_logits),
            "patch_members": member_indices,
        }
        return refined_embeddings, auxiliary

    def forward(
        self,
        antigen_positions: torch.Tensor,
        antigen_features: torch.Tensor,
        antigen_embeddings: torch.Tensor,
        antibody_embeddings: torch.Tensor,
        antigen_batch: torch.Tensor,
        antibody_batch: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        refined = torch.empty_like(antigen_embeddings)
        residue_prob = antigen_embeddings.new_zeros(antigen_embeddings.size(0))
        residue_logits = antigen_embeddings.new_zeros(antigen_embeddings.size(0))
        patch_prob_parts: List[torch.Tensor] = []
        patch_logit_parts: List[torch.Tensor] = []
        patch_member_parts: List[torch.Tensor] = []
        patch_batch_parts: List[torch.Tensor] = []

        num_graphs = int(antigen_batch.max().item()) + 1
        max_members = 0
        per_graph_members: List[torch.Tensor] = []

        for graph_index in range(num_graphs):
            antigen_indices = torch.where(antigen_batch == graph_index)[0]
            antibody_indices = torch.where(antibody_batch == graph_index)[0]
            if antigen_indices.numel() == 0 or antibody_indices.numel() == 0:
                if antigen_indices.numel() > 0:
                    refined[antigen_indices] = antigen_embeddings[antigen_indices]
                continue

            graph_refined, auxiliary = self._refine_graph(
                antigen_positions[antigen_indices],
                antigen_features[antigen_indices],
                antigen_embeddings[antigen_indices],
                antibody_embeddings[antibody_indices],
            )
            refined[antigen_indices] = graph_refined
            residue_prob[antigen_indices] = auxiliary["residue_prob"]
            residue_logits[antigen_indices] = auxiliary["residue_logits"]
            patch_prob_parts.append(auxiliary["patch_prob"])
            patch_logit_parts.append(auxiliary["patch_logits"])
            global_members = antigen_indices[auxiliary["patch_members"]]
            per_graph_members.append(global_members)
            max_members = max(max_members, global_members.size(1))
            patch_batch_parts.append(
                torch.full(
                    (global_members.size(0),),
                    graph_index,
                    dtype=torch.long,
                    device=antigen_batch.device,
                )
            )

        for global_members in per_graph_members:
            if global_members.size(1) < max_members:
                global_members = F.pad(
                    global_members,
                    (0, max_members - global_members.size(1)),
                    value=-1,
                )
            patch_member_parts.append(global_members)

        empty_long = torch.empty((0,), dtype=torch.long, device=antigen_batch.device)
        auxiliary_outputs = {
            "surface_residue_prob": residue_prob,
            "surface_residue_logits": residue_logits,
            "surface_patch_prob": (
                torch.cat(patch_prob_parts) if patch_prob_parts else residue_prob.new_empty((0,))
            ),
            "surface_patch_logits": (
                torch.cat(patch_logit_parts) if patch_logit_parts else residue_prob.new_empty((0,))
            ),
            "surface_patch_members": (
                torch.cat(patch_member_parts)
                if patch_member_parts
                else torch.empty((0, 0), dtype=torch.long, device=antigen_batch.device)
            ),
            "surface_patch_batch": (
                torch.cat(patch_batch_parts) if patch_batch_parts else empty_long
            ),
        }
        return refined, auxiliary_outputs
