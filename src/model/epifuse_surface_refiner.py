"""Mask-aware, coverage-adaptive surface refinement for EpiFuse."""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn

from model.surfbind_feature_patch import SurfbindFeaturePatchRefiner


def _initial_gate_bias(value: float) -> float:
    value = min(max(float(value), 1e-4), 1.0 - 1e-4)
    return math.log(value / (1.0 - value))


class EpiFuseSurfaceRefiner(SurfbindFeaturePatchRefiner):
    """Fuse molecular-surface descriptors with validity-aware learned gates."""

    def __init__(
        self,
        *args,
        coverage_radius: float = 12.0,
        gate_hidden_dim: int = 128,
        use_adaptive_gates: bool = True,
        use_surface_mask: bool = True,
        raad_feature_dim: int = 105,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if coverage_radius <= 0.0:
            raise ValueError("surface coverage_radius must be positive")

        self.coverage_radius = float(coverage_radius)
        self.use_adaptive_gates = bool(use_adaptive_gates)
        self.use_surface_mask = bool(use_surface_mask)
        self.raad_feature_dim = int(raad_feature_dim)
        surface_dim = self.residue_head.in_features
        residue_dim = self.residue_fusion[0].out_features

        self.surface_feature_gate = nn.Sequential(
            nn.Linear(surface_dim * 2 + 1, gate_hidden_dim),
            nn.SiLU(),
            nn.Linear(gate_hidden_dim, surface_dim),
        )
        self.residue_update_gate = nn.Sequential(
            nn.Linear(residue_dim + surface_dim, gate_hidden_dim),
            nn.SiLU(),
            nn.Linear(gate_hidden_dim, residue_dim),
        )

        feature_output = self.surface_feature_gate[-1]
        residue_output = self.residue_update_gate[-1]
        nn.init.zeros_(feature_output.weight)
        nn.init.constant_(
            feature_output.bias, _initial_gate_bias(self.surface_feature_scale)
        )
        nn.init.zeros_(residue_output.weight)
        nn.init.constant_(
            residue_output.bias, _initial_gate_bias(self.surface_residual_scale)
        )

    def _adaptive_center_indices(self, positions: torch.Tensor) -> torch.Tensor:
        """Run deterministic FPS until the requested spatial coverage is met."""
        num_points = positions.size(0)
        minimum = min(num_points, self.min_patches)
        maximum = min(num_points, self.max_patches)
        if num_points <= minimum:
            return torch.arange(num_points, device=positions.device)

        centroid = positions.mean(dim=0, keepdim=True)
        first = torch.argmax(torch.sum((positions - centroid) ** 2, dim=-1))
        selected = [first]
        selected_mask = torch.zeros(
            num_points, dtype=torch.bool, device=positions.device
        )
        selected_mask[first] = True
        min_distance_sq = torch.sum((positions - positions[first]) ** 2, dim=-1)
        radius_sq = self.coverage_radius * self.coverage_radius

        while len(selected) < maximum:
            coverage_met = bool(min_distance_sq.max() <= radius_sq)
            if len(selected) >= minimum and coverage_met:
                break
            candidate_scores = min_distance_sq.masked_fill(selected_mask, -1.0)
            next_index = torch.argmax(candidate_scores)
            if bool(candidate_scores[next_index] < 0.0):
                break
            selected.append(next_index)
            selected_mask[next_index] = True
            candidate = torch.sum(
                (positions - positions[next_index]) ** 2, dim=-1
            )
            min_distance_sq = torch.minimum(min_distance_sq, candidate)

        return torch.stack(selected).long()

    def _partition_patches(
        self, positions: torch.Tensor, point_features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        center_indices = self._adaptive_center_indices(positions)
        center_positions = positions[center_indices]
        member_count = min(self.patch_neighbors, positions.size(0))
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

    def _encode_surface_update(
        self,
        molecular_surface: torch.Tensor,
        surface_mask: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Encode residue-pooled surface descriptors before patch construction."""
        return self.surface_feature_encoder(molecular_surface)

    def _apply_residue_update(
        self,
        antigen_embeddings: torch.Tensor,
        antibody_embeddings: torch.Tensor,
        residue_gate: torch.Tensor,
        residue_update: torch.Tensor,
    ) -> torch.Tensor:
        """Write the surface residual back to antigen residues."""
        return antigen_embeddings + residue_gate * residue_update

    def _refine_graph(
        self,
        positions: torch.Tensor,
        residue_features: torch.Tensor,
        antigen_embeddings: torch.Tensor,
        antibody_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        expected_dim = self.raad_feature_dim + self.surface_feature_dim + 1
        if residue_features.size(-1) != expected_dim:
            raise ValueError(
                "EpiFuse expected RAAD, molecular-surface, and mask features "
                f"with dimension {expected_dim}, got {residue_features.size(-1)}"
            )

        raad_features = residue_features[:, :self.raad_feature_dim]
        surface_start = self.raad_feature_dim
        surface_end = surface_start + self.surface_feature_dim
        molecular_surface = residue_features[:, surface_start:surface_end].to(
            antigen_embeddings.dtype
        )
        surface_mask = residue_features[:, surface_end:].to(
            antigen_embeddings.dtype
        ).clamp(0.0, 1.0)
        if not self.use_surface_mask:
            surface_mask = torch.ones_like(surface_mask)

        one_hot = raad_features[:, :20].to(antigen_embeddings.dtype)
        chemistry = self._chemical_features(one_hot)
        if not self.use_chemical_features:
            chemistry = torch.zeros_like(chemistry)
        with torch.no_grad():
            geometry = self._local_geometry(positions.detach()).to(
                antigen_embeddings.dtype
            )

        base_point_features = self.point_encoder(
            torch.cat([one_hot, chemistry, geometry], dim=-1)
        )
        molecular_surface = torch.nan_to_num(
            molecular_surface, nan=0.0, posinf=1.0, neginf=-1.0
        ).clamp(-1.0, 1.0)
        surface_update = self._encode_surface_update(
            molecular_surface, surface_mask, positions
        )
        surface_gate = (
            torch.sigmoid(
                self.surface_feature_gate(
                    torch.cat(
                        [base_point_features, surface_update, surface_mask], dim=-1
                    )
                )
            )
            if self.use_adaptive_gates
            else torch.ones_like(surface_update)
        )
        point_features = self.surface_point_norm(
            base_point_features
            + surface_mask * surface_gate * surface_update
        )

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

        interpolated = self._interpolate(
            positions, center_positions, patch_features
        )
        fine_features = self.fine_projection(
            torch.cat([point_features, interpolated], dim=-1)
        )
        fusion_input = torch.cat([antigen_embeddings, fine_features], dim=-1)
        residue_update = self.residue_fusion(fusion_input)
        residue_gate = (
            torch.sigmoid(self.residue_update_gate(fusion_input))
            if self.use_adaptive_gates
            else torch.ones_like(residue_update)
        )
        refined_embeddings = self._apply_residue_update(
            antigen_embeddings, antibody_embeddings, residue_gate, residue_update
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



