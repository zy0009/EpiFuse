"""EpiFormer with residue-pooled molecular-surface descriptors."""

from typing import Any, Dict

import torch

from model.epiformer_surface import EpiformerSurfaceModel
from model.surfbind_feature_patch import SurfbindFeaturePatchRefiner


class EpiformerSurfbindFeaturesModel(EpiformerSurfaceModel):
    """Keep the surface-patch hierarchy while adding real-surface descriptors."""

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

        self.surface_feature_dim = int(feature_setting("dim", 32))
        self.surface_refiner = SurfbindFeaturePatchRefiner(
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
        )

    def _surface_input_features(
        self, hetero_data: Dict[str, Any]
    ) -> torch.Tensor:
        store = hetero_data["ag_res"]
        if not hasattr(store, "surface_x"):
            raise ValueError(
                "epiformer_surfbind_features requires ag_res.surface_x. "
                "Run data/precompute_surfbind_residue_features.py and select "
                "the generated *_surfbind.pkl dataset."
            )
        surface_x = store.surface_x
        if surface_x.dim() != 2 or surface_x.size(0) != store.x.size(0):
            raise ValueError(
                "ag_res.surface_x must have shape [num_antigen_residues, "
                f"{self.surface_feature_dim}], got {tuple(surface_x.shape)}"
            )
        if surface_x.size(1) != self.surface_feature_dim:
            raise ValueError(
                f"Expected {self.surface_feature_dim} surface features, "
                f"got {surface_x.size(1)}"
            )
        if not bool(torch.isfinite(surface_x).all()):
            raise ValueError("ag_res.surface_x contains NaN or Inf values")
        return torch.cat([store.x, surface_x.to(store.x.dtype)], dim=-1)
