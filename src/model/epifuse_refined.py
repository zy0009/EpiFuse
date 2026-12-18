"""Interleaved, mask-aware EpiFuse model variant."""

from typing import Any, Dict

import torch

from model.encoder_gated import GatedDualGraphEncoder
from model.epiformer_surfbind_features import EpiformerSurfbindFeaturesModel
from model.epifuse_surface_refiner import EpiFuseSurfaceRefiner


class EpiFuseRefinedModel(EpiformerSurfbindFeaturesModel):
    """Interleave antibody-conditioned surface refinement with graph reasoning."""

    surface_refiner_class = EpiFuseSurfaceRefiner

    def _create_encoder(self, encoder_params, evo_cfg):
        return GatedDualGraphEncoder(
            **encoder_params,
            gate_hidden_dim=int(getattr(evo_cfg, "gate_hidden_dim", 128)),
            gate_initial_value=float(getattr(evo_cfg, "gate_initial_value", 0.05)),
            use_adaptive_interaction_gates=bool(getattr(evo_cfg, "use_adaptive_interaction_gates", True)),
        )

    def __init__(self, cfg):
        super().__init__(cfg)
        evo_cfg = cfg.model.epiformer
        surface_cfg = getattr(evo_cfg, "surface_patch", None)
        feature_cfg = getattr(evo_cfg, "surfbind_features", None)

        def surface_setting(name, default):
            return (
                getattr(surface_cfg, name, default)
                if surface_cfg is not None
                else default
            )

        def feature_setting(name, default):
            return (
                getattr(feature_cfg, name, default)
                if feature_cfg is not None
                else default
            )

        self.interleave_after_layer = int(
            surface_setting("interleave_after_layer", 2)
        )
        self.surface_enabled = bool(surface_setting("enabled", True))
        self.interleave_mode = str(surface_setting("interleave_mode", "interleaved"))
        if self.interleave_mode not in {"interleaved", "post_encoder"}:
            raise ValueError("surface_patch.interleave_mode must be 'interleaved' or 'post_encoder'")
        num_encoder_layers = len(self.epiformer_encoder.epiformer_blocks)
        if self.surface_enabled and self.interleave_mode == "interleaved" and not 1 <= self.interleave_after_layer < num_encoder_layers:
            raise ValueError(
                "surface interleave_after_layer must be between 1 and "
                f"{num_encoder_layers - 1}"
            )

        self.surface_refiner = self.surface_refiner_class(
            residue_dim=int(evo_cfg.residue_dim),
            surface_dim=int(surface_setting("dim", evo_cfg.residue_dim)),
            n_heads=int(surface_setting("n_heads", evo_cfg.n_heads)),
            num_layers=int(surface_setting("num_layers", 2)),
            point_neighbors=int(surface_setting("point_neighbors", 12)),
            patch_neighbors=int(surface_setting("patch_neighbors", 25)),
            interpolation_neighbors=int(
                surface_setting("interpolation_neighbors", 3)
            ),
            downsample_ratio=float(surface_setting("downsample_ratio", 0.1)),
            min_patches=int(surface_setting("min_patches", 4)),
            max_patches=int(surface_setting("max_patches", 64)),
            num_rbf=int(surface_setting("num_rbf", 16)),
            max_distance=float(surface_setting("max_distance", 32.0)),
            dropout=float(surface_setting("dropout", evo_cfg.dropout)),
            activation=str(getattr(evo_cfg, "activation", "silu")),
            use_chemical_features=bool(
                surface_setting("use_chemical_features", True)
            ),
            use_binder_attention=bool(
                surface_setting("use_binder_attention", True)
            ),
            binder_residual_scale=float(
                surface_setting("binder_residual_scale", 0.1)
            ),
            surface_residual_scale=float(
                surface_setting("surface_residual_scale", 0.1)
            ),
            surface_feature_dim=self.surface_feature_dim,
            surface_feature_scale=float(feature_setting("residual_scale", 0.1)),
            coverage_radius=float(surface_setting("coverage_radius", 12.0)),
            gate_hidden_dim=int(surface_setting("gate_hidden_dim", 128)),
            use_adaptive_gates=bool(surface_setting("use_adaptive_gates", True)),
            use_surface_mask=bool(surface_setting("use_surface_mask", True)),
            raad_feature_dim=int(getattr(evo_cfg, "geo_dim", 105)),
        )

    def _surface_input_features(
        self, hetero_data: Dict[str, Any]
    ) -> torch.Tensor:
        store = hetero_data["ag_res"]
        if not hasattr(store, "surface_x") or not hasattr(store, "surface_mask"):
            raise ValueError(
                "epifuse_refined requires ag_res.surface_x and "
                "ag_res.surface_mask from surface preprocessing"
            )
        surface_x = store.surface_x
        surface_mask = store.surface_mask
        if surface_x.shape != (store.x.size(0), self.surface_feature_dim):
            raise ValueError(
                "ag_res.surface_x must have shape "
                f"[{store.x.size(0)}, {self.surface_feature_dim}], got "
                f"{tuple(surface_x.shape)}"
            )
        if surface_mask.reshape(-1).size(0) != store.x.size(0):
            raise ValueError("ag_res.surface_mask must have one value per antigen residue")
        return torch.cat(
            [
                store.x,
                surface_x.to(store.x.dtype),
                surface_mask.reshape(-1, 1).to(store.x.dtype),
            ],
            dim=-1,
        )

    def _refine_interaction_outputs(self, outputs, antigen_positions, antibody_positions, antigen_embeddings=None, antibody_embeddings=None):
        return outputs

    def forward(self, hetero_data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        if self.use_gradient_checkpointing and self.training:
            raise ValueError(
                "epifuse_refined does not support gradient checkpointing with "
                "interleaved surface refinement"
            )

        antigen_features = self._surface_input_features(hetero_data) if self.surface_enabled else None
        antigen_positions = hetero_data["ag_res"].pos.detach()
        ag_batch = hetero_data["ag_res"].batch
        ab_batch = hetero_data["ab_res"].batch
        surface_outputs = None

        def interleave_surface(block_index, ag_embeddings, ab_embeddings):
            nonlocal surface_outputs
            if (not self.surface_enabled) or self.interleave_mode != "interleaved" or block_index + 1 != self.interleave_after_layer:
                return ag_embeddings, ab_embeddings
            ag_embeddings, surface_outputs = self.surface_refiner(
                antigen_positions=antigen_positions,
                antigen_features=antigen_features,
                antigen_embeddings=ag_embeddings,
                antibody_embeddings=ab_embeddings,
                antigen_batch=ag_batch,
                antibody_batch=ab_batch,
            )
            return ag_embeddings, ab_embeddings

        encoder_output = self.epiformer_encoder(
            hetero_data,
            "ag",
            "ab",
            block_callback=interleave_surface if self.surface_enabled and self.interleave_mode == "interleaved" else None,
        )
        ag_embeddings, ab_embeddings = encoder_output[:2]
        if self.surface_enabled and self.interleave_mode == "post_encoder":
            ag_embeddings, surface_outputs = self.surface_refiner(
                antigen_positions=antigen_positions,
                antigen_features=antigen_features,
                antigen_embeddings=ag_embeddings,
                antibody_embeddings=ab_embeddings,
                antigen_batch=ag_batch,
                antibody_batch=ab_batch,
            )
        elif not self.surface_enabled:
            surface_outputs = {}
        elif surface_outputs is None:
            raise RuntimeError("interleaved surface refinement was not executed")

        self._ensure_finite("interleaved encoder", ag_embeddings=ag_embeddings, ab_embeddings=ab_embeddings, **surface_outputs)
        gradient_values = {"ag_embeddings": ag_embeddings, "ab_embeddings": ab_embeddings}
        if surface_outputs:
            gradient_values.update({
                "surface_residue_logits": surface_outputs["surface_residue_logits"],
                "surface_patch_logits": surface_outputs["surface_patch_logits"],
            })
        self._watch_gradient("interleaved_encoder_output", **gradient_values)

        num_graphs = int(ag_batch.max().item()) + 1
        total_ag = ag_embeddings.size(0)
        total_ab = ab_embeddings.size(0)
        device = ag_embeddings.device
        interaction_matrix = torch.zeros(total_ag, total_ab, device=device)
        distance_logits = (
            torch.zeros(total_ag, total_ab, 5, device=device)
            if self.decoder.predict_distances
            else None
        )

        epitope_prob_parts = []
        paratope_prob_parts = []
        for graph_index in range(num_graphs):
            ag_indices = torch.where(ag_batch == graph_index)[0]
            ab_indices = torch.where(ab_batch == graph_index)[0]
            if ag_indices.numel() == 0 or ab_indices.numel() == 0:
                continue

            outputs = self.decoder(
                ag_embeddings[ag_indices].unsqueeze(0),
                ab_embeddings[ab_indices].unsqueeze(0),
            )
            outputs = self._refine_interaction_outputs(
                outputs,
                antigen_positions[ag_indices],
                hetero_data["ab_res"].pos[ab_indices].detach(),
                ag_embeddings[ag_indices],
                ab_embeddings[ab_indices],
            )
            ag_grid, ab_grid = torch.meshgrid(
                ag_indices, ab_indices, indexing="ij"
            )
            interaction_matrix[ag_grid, ab_grid] = outputs[
                "interaction_matrix"
            ].squeeze(0)
            if (
                distance_logits is not None
                and outputs.get("distance_logits") is not None
            ):
                graph_distances = outputs["distance_logits"]
                if graph_distances.dim() == 4:
                    graph_distances = graph_distances.squeeze(0)
                distance_logits[ag_grid, ab_grid] = graph_distances

            epitope_prob_parts.append(outputs["epitope_prob"].reshape(-1))
            paratope_prob_parts.append(outputs["paratope_prob"].reshape(-1))

        epitope_prob = (
            torch.cat(epitope_prob_parts)
            if epitope_prob_parts
            else ag_embeddings.new_empty((0,))
        )
        paratope_prob = (
            torch.cat(paratope_prob_parts)
            if paratope_prob_parts
            else ab_embeddings.new_empty((0,))
        )
        result = {
            "interaction_matrix": interaction_matrix,
            "epitope_prob": epitope_prob,
            "paratope_prob": paratope_prob,
            "epitope_pred": (epitope_prob > self.epi_threshold).float(),
            "paratope_pred": (paratope_prob > self.para_threshold).float(),
            "ag_embed": ag_embeddings,
            "ab_embed": ab_embeddings,
            "gate_statistics": self.epiformer_encoder.gate_statistics(),
            **surface_outputs,
        }
        if distance_logits is not None:
            result["distance_logits"] = distance_logits
        self._ensure_finite(
            "interaction decoder",
            interaction_matrix=interaction_matrix,
            epitope_prob=epitope_prob,
            paratope_prob=paratope_prob,
            distance_logits=distance_logits,
        )
        return result



