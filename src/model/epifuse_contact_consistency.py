"""Geometry-local smoothing of predicted contact evidence before node pooling."""

import torch

from model.epifuse_refined import EpiFuseRefinedModel


class EpiFuseContactConsistencyModel(EpiFuseRefinedModel):
    """Use chain-internal neighborhoods to refine the predicted contact map."""

    def __init__(self, cfg):
        super().__init__(cfg)
        setting = getattr(cfg.model.decoder, "contact_consistency", None)
        self.consistency_mode = str(getattr(setting, "mode", "both"))
        self.consistency_alpha = float(getattr(setting, "alpha", 0.2))
        self.consistency_radius = float(getattr(setting, "radius", 8.0))
        self.consistency_neighbors = int(getattr(setting, "neighbors", 6))
        if self.consistency_mode not in {"off", "ag", "ab", "both"}:
            raise ValueError("contact_consistency.mode must be off, ag, ab, or both")
        if not 0.0 <= self.consistency_alpha <= 1.0:
            raise ValueError("contact_consistency.alpha must be in [0, 1]")
        if self.consistency_radius <= 0 or self.consistency_neighbors < 1:
            raise ValueError("contact_consistency.radius and neighbors must be positive")
        if self.decoder.sampling_strat != "learned_logsumexp":
            raise ValueError("contact consistency requires learned_logsumexp pooling")

    def _neighbor_average(self, scores, positions, axis):
        count = positions.size(0)
        if count < 2:
            return scores
        with torch.no_grad():
            distances = torch.cdist(positions.detach().float(), positions.detach().float())
            distances.fill_diagonal_(float("inf"))
            k = min(self.consistency_neighbors, count - 1)
            near_dist, near_idx = distances.topk(k, dim=-1, largest=False)
            weights = torch.exp(-0.5 * (near_dist / self.consistency_radius).square())
            weights = weights * (near_dist <= self.consistency_radius)
            normalizer = weights.sum(dim=-1, keepdim=True)
            weights = weights / normalizer.clamp_min(1e-8)
        if axis == 0:
            average = (scores[near_idx] * weights.to(scores.dtype).unsqueeze(-1)).sum(1)
        else:
            average = (
                scores[:, near_idx] * weights.to(scores.dtype).unsqueeze(0)
            ).sum(-1)
        if axis == 0:
            return torch.where(normalizer > 0, average, scores)
        return torch.where(normalizer.squeeze(-1)[None, :] > 0, average, scores)

    def _refine_interaction_outputs(self, outputs, antigen_positions, antibody_positions, antigen_embeddings=None, antibody_embeddings=None):
        if self.consistency_mode == "off" or self.consistency_alpha == 0.0:
            return outputs
        original = outputs["interaction_matrix"]
        scores = original.squeeze(0)
        if self.consistency_mode in {"ag", "both"}:
            support = self._neighbor_average(scores, antigen_positions, axis=0)
        else:
            support = scores
        if self.consistency_mode in {"ab", "both"}:
            support = self._neighbor_average(support, antibody_positions, axis=1)
        refined = torch.lerp(scores, support, self.consistency_alpha).unsqueeze(0)
        epitope_prob, paratope_prob = self.decoder._learned_logsumexp_pooling(refined)
        outputs["interaction_matrix"] = refined
        outputs["epitope_prob"] = epitope_prob.squeeze(0)
        outputs["paratope_prob"] = paratope_prob.squeeze(0)
        return outputs
