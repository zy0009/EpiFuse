"""Surface-patch EpiFormer variant inspired by SurfBind."""

from typing import Any, Dict

import torch
import torch.utils.checkpoint as checkpoint

from model.epiformer import EpiformerModel
from model.surface_patch import SurfacePatchRefiner


class EpiformerSurfaceModel(EpiformerModel):
    """Refine EpiFormer antigen embeddings through a surface-patch hierarchy."""

    def __init__(self, cfg):
        super().__init__(cfg)
        evo_cfg = cfg.model.epiformer
        surface_cfg = getattr(evo_cfg, "surface_patch", None)

        def setting(name, default):
            return getattr(surface_cfg, name, default) if surface_cfg is not None else default

        self.check_finite = bool(setting("check_finite", True))
        self.diagnose_nonfinite_gradients = bool(
            setting("diagnose_nonfinite_gradients", True)
        )
        self.decoder.gradient_diagnostics_enabled = self.diagnose_nonfinite_gradients

        self.surface_refiner = SurfacePatchRefiner(
            residue_dim=int(evo_cfg.residue_dim),
            surface_dim=int(setting("dim", evo_cfg.residue_dim)),
            n_heads=int(setting("n_heads", evo_cfg.n_heads)),
            num_layers=int(setting("num_layers", 2)),
            point_neighbors=int(setting("point_neighbors", 12)),
            patch_neighbors=int(setting("patch_neighbors", 25)),
            interpolation_neighbors=int(setting("interpolation_neighbors", 3)),
            downsample_ratio=float(setting("downsample_ratio", 0.1)),
            min_patches=int(setting("min_patches", 4)),
            max_patches=int(setting("max_patches", 64)),
            num_rbf=int(setting("num_rbf", 16)),
            max_distance=float(setting("max_distance", 32.0)),
            dropout=float(setting("dropout", evo_cfg.dropout)),
            activation=str(getattr(evo_cfg, "activation", "silu")),
            use_chemical_features=bool(setting("use_chemical_features", True)),
            use_binder_attention=bool(setting("use_binder_attention", True)),
            binder_residual_scale=float(setting("binder_residual_scale", 0.1)),
            surface_residual_scale=float(setting("surface_residual_scale", 0.1)),
        )

    def _surface_input_features(
        self, hetero_data: Dict[str, Any]
    ) -> torch.Tensor:
        """Return the residue descriptors consumed only by the surface branch."""
        return hetero_data["ag_res"].x

    def _ensure_finite(self, stage: str, **tensors: torch.Tensor) -> None:
        """Fail at the first corrupt surface stage with actionable statistics."""
        if not self.check_finite:
            return

        checks = {
            name: torch.isfinite(value).all()
            for name, value in tensors.items()
            if value is not None
        }
        if not checks or bool(torch.stack(list(checks.values())).all()):
            return

        details = []
        for name, is_finite in checks.items():
            if bool(is_finite):
                continue
            value = tensors[name].detach()
            finite = torch.isfinite(value)
            bad_count = int((~finite).sum().item())
            finite_values = value[finite]
            value_range = (
                f"min={finite_values.min().item():.6g}, "
                f"max={finite_values.max().item():.6g}"
                if finite_values.numel() > 0
                else "no finite values"
            )
            details.append(
                f"{name}: shape={tuple(value.shape)}, nonfinite={bad_count}, {value_range}"
            )
        raise FloatingPointError(
            f"epiformer_surface produced non-finite values after {stage}: "
            + "; ".join(details)
        )

    def _watch_gradient(self, stage: str, **tensors: torch.Tensor) -> None:
        if not self.diagnose_nonfinite_gradients or not self.training:
            return

        for name, tensor in tensors.items():
            if tensor is None or not tensor.requires_grad:
                continue

            def validate(gradient, label=f"{stage}.{name}"):
                finite = torch.isfinite(gradient)
                if bool(finite.all()):
                    return gradient
                raise FloatingPointError(
                    f"non-finite gradient first observed at {label}: "
                    f"shape={tuple(gradient.shape)}, "
                    f"nan={int(torch.isnan(gradient).sum().item())}, "
                    f"inf={int(torch.isinf(gradient).sum().item())}"
                )

            tensor.register_hook(validate)

    def forward(self, hetero_data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        # Epiformer blocks replace node-store x with latent features, so retain
        # the original 105D residue descriptors for surface chemistry.
        antigen_features = self._surface_input_features(hetero_data)
        antigen_positions = hetero_data["ag_res"].pos.detach()

        if self.use_gradient_checkpointing and self.training:
            encoder_output = checkpoint.checkpoint(
                self.epiformer_encoder,
                hetero_data,
                "ag",
                "ab",
                use_reentrant=False,
            )
        else:
            encoder_output = self.epiformer_encoder(hetero_data, "ag", "ab")

        if len(encoder_output) == 3:
            ag_embeddings, ab_embeddings, _ = encoder_output
        else:
            ag_embeddings, ab_embeddings = encoder_output

        self._ensure_finite(
            "EpiFormer encoder",
            ag_embeddings=ag_embeddings,
            ab_embeddings=ab_embeddings,
            ag_positions=hetero_data["ag_res"].pos,
            ab_positions=hetero_data["ab_res"].pos,
        )
        self._watch_gradient(
            "encoder_output",
            ag_embeddings=ag_embeddings,
            ab_embeddings=ab_embeddings,
        )

        ag_batch = hetero_data["ag_res"].batch
        ab_batch = hetero_data["ab_res"].batch
        ag_embeddings, surface_outputs = self.surface_refiner(
            antigen_positions=antigen_positions,
            antigen_features=antigen_features,
            antigen_embeddings=ag_embeddings,
            antibody_embeddings=ab_embeddings,
            antigen_batch=ag_batch,
            antibody_batch=ab_batch,
        )
        self._ensure_finite(
            "surface refinement",
            ag_embeddings=ag_embeddings,
            surface_residue_prob=surface_outputs["surface_residue_prob"],
            surface_patch_prob=surface_outputs["surface_patch_prob"],
            surface_residue_logits=surface_outputs["surface_residue_logits"],
            surface_patch_logits=surface_outputs["surface_patch_logits"],
        )
        self._watch_gradient(
            "surface_output",
            ag_embeddings=ag_embeddings,
            surface_residue_logits=surface_outputs["surface_residue_logits"],
            surface_patch_logits=surface_outputs["surface_patch_logits"],
        )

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

        epitope_prob_list = []
        paratope_prob_list = []
        for graph_index in range(num_graphs):
            ag_indices = torch.where(ag_batch == graph_index)[0]
            ab_indices = torch.where(ab_batch == graph_index)[0]
            if ag_indices.numel() == 0 or ab_indices.numel() == 0:
                continue

            outputs = self.decoder(
                ag_embeddings[ag_indices].unsqueeze(0),
                ab_embeddings[ab_indices].unsqueeze(0),
            )
            ag_grid, ab_grid = torch.meshgrid(ag_indices, ab_indices, indexing="ij")
            interaction_matrix[ag_grid, ab_grid] = outputs["interaction_matrix"].squeeze(0)
            if self.decoder.predict_distances and outputs.get("distance_logits") is not None:
                graph_distances = outputs["distance_logits"]
                if graph_distances.dim() == 4:
                    graph_distances = graph_distances.squeeze(0)
                distance_logits[ag_grid, ab_grid] = graph_distances

            epitope_prob_list.append(outputs["epitope_prob"].reshape(-1))
            paratope_prob_list.append(outputs["paratope_prob"].reshape(-1))

        epitope_prob = (
            torch.cat(epitope_prob_list)
            if epitope_prob_list
            else ag_embeddings.new_empty((0,))
        )
        paratope_prob = (
            torch.cat(paratope_prob_list)
            if paratope_prob_list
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
        self._watch_gradient(
            "model_output",
            interaction_matrix=interaction_matrix,
            epitope_prob=epitope_prob,
            paratope_prob=paratope_prob,
            distance_logits=distance_logits,
        )
        return result
