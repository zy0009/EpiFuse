"""Residue-pooled molecular-surface features for the SurfBind variant."""

from typing import Dict, Tuple

import torch
import torch.nn as nn

from model.surface_patch import SurfacePatchRefiner, _activation


class SurfbindFeaturePatchRefiner(SurfacePatchRefiner):
    """Add precomputed molecular-surface descriptors to residue point tokens."""

    def __init__(
        self,
        *args,
        surface_feature_dim: int = 32,
        surface_feature_scale: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        surface_dim = self.residue_head.in_features
        activation = str(kwargs.get("activation", "silu"))
        dropout = float(kwargs.get("dropout", 0.1))
        self.surface_feature_dim = int(surface_feature_dim)
        self.surface_feature_scale = float(surface_feature_scale)
        self.surface_feature_encoder = nn.Sequential(
            nn.LayerNorm(self.surface_feature_dim),
            nn.Linear(self.surface_feature_dim, surface_dim),
            _activation(activation),
            nn.Dropout(dropout),
            nn.Linear(surface_dim, surface_dim),
        )
        self.surface_point_norm = nn.LayerNorm(surface_dim)

    def _refine_graph(
        self,
        positions: torch.Tensor,
        residue_features: torch.Tensor,
        antigen_embeddings: torch.Tensor,
        antibody_embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        expected_dim = 105 + self.surface_feature_dim
        if residue_features.size(-1) != expected_dim:
            raise ValueError(
                "epiformer_surfbind_features expected concatenated antigen "
                f"features with dimension {expected_dim}, got {residue_features.size(-1)}"
            )

        raad_features = residue_features[:, :105]
        molecular_surface = residue_features[:, 105:].to(antigen_embeddings.dtype)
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
        surface_update = self.surface_feature_encoder(molecular_surface)
        point_features = self.surface_point_norm(
            base_point_features + self.surface_feature_scale * surface_update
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
        residue_update = self.residue_fusion(
            torch.cat([antigen_embeddings, fine_features], dim=-1)
        )
        refined_embeddings = (
            antigen_embeddings + self.surface_residual_scale * residue_update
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
