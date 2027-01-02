"""Distribution-Geometry Feature Alignment and Pseudo-label Optimization.

This module follows Eqs. (6)--(17) of the GeoLISA paper.  An offline warm-up on
source-domain images constructs fixed one-dimensional squared-W2 Wasserstein
barycenters along L fixed unit directions.  Online adaptation aligns target
projections to those fixed 1D barycenters under W1 (Eqs. 7--8) and matches
target channel mean/variance to the corresponding source-domain BN statistics
stored in the frozen source model (Eq. 9).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SlicedWassersteinPrior(nn.Module):
    """Offline 1D squared-W2 source barycenters and online W1 + BN alignment."""

    def __init__(
        self,
        channels: int,
        num_projections: int = 64,
        num_quantiles: int = 256,
        seed: int = 32,
    ) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        directions = torch.randn(channels, num_projections, generator=generator)
        directions = F.normalize(directions, dim=0)
        self.channels = channels
        self.num_projections = num_projections
        self.num_quantiles = num_quantiles
        self.register_buffer("directions", directions)
        self.register_buffer(
            "barycenter", torch.zeros(num_quantiles, num_projections)
        )
        self.register_buffer("source_sum", torch.zeros(channels))
        self.register_buffer("source_sq_sum", torch.zeros(channels))
        self.register_buffer("point_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("warmup_batches", torch.zeros((), dtype=torch.long))

    def _image_points(self, features: Tensor) -> Tensor:
        if features.ndim != 4 or features.shape[1] != self.channels:
            raise ValueError(
                f"expected [B,{self.channels},H,W], got {tuple(features.shape)}"
            )
        b, c, h, w = features.shape
        return features.permute(0, 2, 3, 1).reshape(b, h * w, c)

    def _points(self, features: Tensor) -> Tensor:
        return self._image_points(features).reshape(-1, self.channels)

    def _sorted_projections(self, image_points: Tensor) -> Tensor:
        if image_points.shape[1] != self.num_quantiles:
            raise ValueError(
                f"expected {self.num_quantiles} spatial locations per image, "
                f"got {image_points.shape[1]}"
            )
        projected = image_points @ self.directions.to(dtype=image_points.dtype)
        return projected.sort(dim=1).values

    @torch.no_grad()
    def update(self, features: Tensor) -> None:
        image_points = self._image_points(features.detach()).float()
        sorted_proj = self._sorted_projections(image_points)
        for sample_quantiles in sorted_proj:
            next_count = self.warmup_batches + 1
            self.barycenter.add_(
                (sample_quantiles - self.barycenter) / next_count.float()
            )
            self.warmup_batches.copy_(next_count)
        flat_points = image_points.reshape(-1, self.channels)
        self.source_sum.add_(flat_points.sum(dim=0))
        self.source_sq_sum.add_(flat_points.square().sum(dim=0))
        self.point_count.add_(flat_points.shape[0])

    @property
    def initialized(self) -> bool:
        return bool(self.point_count.item() > 0 and self.warmup_batches.item() > 0)

    def source_moments(self) -> tuple[Tensor, Tensor]:
        if not self.initialized:
            raise RuntimeError("source DGFA prior has not been warmed up")
        count = self.point_count.clamp_min(1).to(self.source_sum.dtype)
        mean = self.source_sum / count
        variance = (self.source_sq_sum / count - mean.square()).clamp_min(0)
        return mean, variance

    def loss(
        self,
        features: Tensor,
        source_mean: Tensor | None = None,
        source_variance: Tensor | None = None,
        align_weight: float = 1.0,
        bn_weight: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(L_geo, L_align, L_bn)`` from paper Eqs. (8)--(11)."""
        if not self.initialized:
            raise RuntimeError("source DGFA prior has not been warmed up")
        image_points = self._image_points(features)
        target_quantiles = self._sorted_projections(image_points)
        reference = self.barycenter.unsqueeze(0).expand_as(target_quantiles)
        # Eq. (8): 1 / (L * N) * sum_l ||q_l(mu_i^t) - \bar{q}_l||_1.
        align = F.l1_loss(target_quantiles, reference)

        if source_mean is None or source_variance is None:
            fallback_mean, fallback_var = self.source_moments()
            if source_mean is None:
                source_mean = fallback_mean
            if source_variance is None:
                source_variance = fallback_var
        source_mean = source_mean.to(device=features.device, dtype=features.dtype)
        source_variance = source_variance.to(
            device=features.device, dtype=features.dtype
        )

        target_mean = image_points.mean(dim=1)
        target_variance = image_points.var(dim=1, unbiased=False)
        # Eq. (9): ||mu_t - mu_s||_2^2 + ||sigma_t - sigma_s||_2^2.
        mean_sq = (target_mean - source_mean.unsqueeze(0)).square().sum(dim=-1)
        var_sq = (target_variance - source_variance.unsqueeze(0)).square().sum(dim=-1)
        bn = (mean_sq + var_sq).mean()
        geo = align_weight * align + bn_weight * bn
        return geo, align, bn

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, projections={self.num_projections}, "
            f"quantiles={self.num_quantiles}, initialized={self.initialized}"
        )


def binary_entropy(probabilities: Tensor, eps: float = 1e-6) -> Tensor:
    p = probabilities.clamp(eps, 1.0 - eps)
    return -(p * p.log() + (1.0 - p) * (1.0 - p).log())


def refine_pseudo_labels(
    logits: Tensor,
    features: Tensor,
    confidence_threshold: float = 0.75,
    entropy_threshold: float = 0.05,
) -> tuple[Tensor, Tensor]:
    """Paper Eqs. (12)--(16), applied with separate masks and prototype pairs.

    Returns detached binary pseudo-labels ``\\hat{y}_v^t`` and detached
    reliability masks ``m_v`` at logit resolution for each nested region
    (OD and OC).  If a region or its complement has no reliable pixels, both
    prototypes are skipped and that region's reliability mask is set to zero.
    """
    probabilities = logits.detach().sigmoid()
    pseudo = probabilities.ge(confidence_threshold)
    reliable = binary_entropy(probabilities).lt(entropy_threshold)

    logit_size = logits.shape[-2:]
    if features.shape[-2:] == logit_size:
        aligned_features = features.detach()
    else:
        aligned_features = F.interpolate(
            features.detach(), logit_size, mode="bilinear", align_corners=False
        )

    b, channels, _, _ = probabilities.shape
    feature_vectors = aligned_features.flatten(2).transpose(1, 2)
    reliability = torch.zeros_like(reliable)
    eps = torch.finfo(aligned_features.dtype).eps

    for batch_index in range(b):
        vectors = feature_vectors[batch_index]
        for channel in range(channels):
            probs = probabilities[batch_index, channel].flatten()
            labels = pseudo[batch_index, channel].flatten()
            mask = reliable[batch_index, channel].flatten()
            obj_mask = mask & labels
            bg_mask = mask & (~labels)
            if not obj_mask.any() or not bg_mask.any():
                continue
            obj_weights = obj_mask.to(probs.dtype) * probs
            bg_weights = bg_mask.to(probs.dtype) * (1.0 - probs)
            if obj_weights.sum() <= eps or bg_weights.sum() <= eps:
                continue
            obj_proto = (vectors * obj_weights[:, None]).sum(0) / obj_weights.sum()
            bg_proto = (vectors * bg_weights[:, None]).sum(0) / bg_weights.sum()
            obj_dist = torch.linalg.vector_norm(vectors - obj_proto, dim=1)
            bg_dist = torch.linalg.vector_norm(vectors - bg_proto, dim=1)
            agrees = torch.where(labels, obj_dist < bg_dist, bg_dist < obj_dist)
            reliability[batch_index, channel] = (mask & agrees).reshape(logit_size)

    return pseudo.to(logits.dtype), reliability.to(logits.dtype)


def masked_binary_cross_entropy(
    logits: Tensor, pseudo_labels: Tensor, reliability: Tensor
) -> Tensor:
    """Paper Eq. (17): masked sum over pixels/regions with dL/da_v = m_v(p_v - y_v)."""
    per_pixel = F.binary_cross_entropy_with_logits(
        logits, pseudo_labels, reduction="none"
    )
    return (per_pixel * reliability).sum()
