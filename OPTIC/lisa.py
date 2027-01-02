"""GeoLISA continual test-time adaptation for OD/OC segmentation.

This implementation is calibrated to the equations, architecture, and VPTTA
baseline protocol in the paper.  It requires no target labels for adaptation;
when target masks are available, they are read only after prediction to report
Dice and ASSD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataloaders.OPTIC_dataloader import OPTIC_dataset
from dataloaders.convert_csv_to_list import convert_labeled_list
from dataloaders.transform import collate_fn_wo_transform
from networks.ResUnet import ResUnet
from networks.dgfa import (
    SlicedWassersteinPrior,
    masked_binary_cross_entropy,
    refine_pseudo_labels,
)
from networks.semantic_anchor import (
    SAMVisualEncoder,
    SemanticAnchorInducer,
    load_text_embeddings,
)
from utils.metrics import calculate_metrics

# Canonical domain order A--E in the paper (Section IV-A and Section IV-C).
OPTIC_DOMAINS: tuple[str, ...] = (
    "RIM_ONE_r3",
    "REFUGE",
    "ORIGA",
    "REFUGE_Valid",
    "Drishti_GS",
)
DGFA_STAGE_SPECS: dict[str, tuple[int, int]] = {
    # stage_name -> (resnet34_channels, spatial_stride)
    "layer1": (64, 4),
    "layer2": (128, 8),
    "layer3": (256, 16),
    "layer4": (512, 32),
}


def domain_csvs(domain: str) -> list[str]:
    if domain == "REFUGE_Valid":
        return ["REFUGE_Valid.csv"]
    return [f"{domain}_train.csv", f"{domain}_test.csv"]


def build_loader(
    root: str,
    domains: list[str],
    image_size: int,
    workers: int,
    max_samples: int | None = None,
) -> DataLoader:
    csvs = [csv_name for domain in domains for csv_name in domain_csvs(domain)]
    images, masks = convert_labeled_list(root, csvs)
    dataset = OPTIC_dataset(root, images, masks, image_size, img_normalize=True)
    if max_samples is not None:
        dataset = Subset(dataset, range(min(max_samples, len(dataset))))
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn_wo_transform,
    )


def _apply_bn(bn: nn.BatchNorm2d, x: Tensor, mix: float) -> Tensor:
    """Apply frozen source BN or VPTTA's non-mutating per-image BN blend."""
    if mix <= 0.0:
        return bn(x)
    with torch.no_grad():
        x_det = x.detach().float()
        use_unbiased = (x_det.shape[2] * x_det.shape[3]) > 1
        var, mu = torch.var_mean(
            x_det, dim=(2, 3), unbiased=use_unbiased, keepdim=True
        )
        src_mu = bn.running_mean.float().view(1, -1, 1, 1)
        src_var = bn.running_var.float().view(1, -1, 1, 1)
        blended_mu = torch.lerp(src_mu, mu, float(mix))
        blended_var = torch.lerp(src_var, var, float(mix))
        inv_std = torch.rsqrt(blended_var + bn.eps)
    weight = bn.weight.float().view(1, -1, 1, 1)
    bias = bn.bias.float().view(1, -1, 1, 1)
    out = (x.float() - blended_mu) * (inv_std * weight) + bias
    return out.to(dtype=x.dtype)


def _run_res_block(
    block: nn.Module, x: Tensor, mix: float, tap_pre_bn: bool = False
) -> tuple[Tensor, Tensor | None]:
    residual = x
    if block.downsample is not None:
        down_conv, down_bn = block.downsample[0], block.downsample[1]
        residual = _apply_bn(down_bn, down_conv(x), mix)

    if hasattr(block, "conv3") and hasattr(block, "bn3"):
        out = block.relu(_apply_bn(block.bn1, block.conv1(x), mix))
        out = block.relu(_apply_bn(block.bn2, block.conv2(out), mix))
        pre_bn = block.conv3(out)
        out = block.relu(_apply_bn(block.bn3, pre_bn, mix) + residual)
    else:
        out = block.relu(_apply_bn(block.bn1, block.conv1(x), mix))
        pre_bn = block.conv2(out)
        out = block.relu(_apply_bn(block.bn2, pre_bn, mix) + residual)
    return out, (pre_bn if tap_pre_bn else None)


def _encoder_forward(
    res: nn.Module,
    images: Tensor,
    dgfa_layer: str = "layer2",
    bn_mix: float = 0.0,
) -> tuple[Tensor, list[Tensor], Tensor]:
    """Run ResNet encoder without mutating stored BN buffers and tap pre-BN features."""
    if dgfa_layer not in DGFA_STAGE_SPECS:
        raise ValueError(f"unsupported dgfa_layer: {dgfa_layer}")
    sfs: list[Tensor] = []
    x = res.conv1(images)
    x = _apply_bn(res.bn1, x, bn_mix)
    x = res.relu(x)
    sfs.append(x)
    x = res.maxpool(x)

    tapped: Tensor | None = None
    for stage_name in ("layer1", "layer2", "layer3", "layer4"):
        stage = getattr(res, stage_name)
        blocks = list(stage.children())
        for idx, block in enumerate(blocks):
            is_tap = stage_name == dgfa_layer and idx == len(blocks) - 1
            x, pre_bn = _run_res_block(block, x, bn_mix, tap_pre_bn=is_tap)
            if is_tap:
                tapped = pre_bn
        sfs.append(x)

    if tapped is None:
        raise RuntimeError(f"failed to tap encoder stage {dgfa_layer}")
    return x, sfs, tapped


def encoder_bn_statistics(
    model: ResUnet, dgfa_layer: str = "layer2"
) -> tuple[Tensor, Tensor]:
    """Return stored source ``(running_mean, running_var)`` for ``dgfa_layer``."""
    stage = getattr(model.res, dgfa_layer)
    last = list(stage.children())[-1]
    bn_layer = last.bn3 if hasattr(last, "bn3") else last.bn2
    return bn_layer.running_mean.detach(), bn_layer.running_var.detach()


def source_forward(
    model: ResUnet,
    images: Tensor,
    dgfa_layer: str = "layer2",
    bn_mix: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return logits, tapped encoder pre-BN geometry feature, and penultimate feature."""
    bottleneck, skips, geometry = _encoder_forward(
        model.res, images, dgfa_layer=dgfa_layer, bn_mix=bn_mix
    )
    x = F.relu(bottleneck)
    x = model.up1(x, skips[3])
    x = model.up2(x, skips[2])
    x = model.up3(x, skips[1])
    x = model.up4(x, skips[0])
    x = model.up5(x)
    head = F.relu(model.bnout(x))
    return model.seg_head(head), geometry, head


def vptta_bn_mix(step_index: int, warm_n: float) -> float:
    """VPTTA warm-up mixing factor m_t = 1 / (1 + sqrt(t) / warm_n)."""
    if warm_n <= 0.0 or step_index <= 0:
        return 0.0
    return float(1.0 / (1.0 + math.sqrt(step_index) / warm_n))


@lru_cache(maxsize=32)
def _fov_grid(
    height: int, width: int, scale_step: int, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    scale = 1.25 ** (-scale_step)
    theta = torch.tensor(
        [[[scale, 0.0, 0.0], [0.0, scale, 0.0]]], device=device, dtype=dtype
    )
    grid = F.affine_grid(theta, (1, 1, height, width), align_corners=False)
    valid_y = grid[..., 1].abs() <= (1.0 - 1.0 / max(height, 1))
    valid_x = grid[..., 0].abs() <= (1.0 - 1.0 / max(width, 1))
    return grid, (valid_y & valid_x).unsqueeze(1)


def _warp_fov(x: Tensor, scale_step: int) -> Tensor:
    if scale_step == 0:
        return x
    h, w = x.shape[-2:]
    grid, _ = _fov_grid(h, w, scale_step, x.device, x.dtype)
    return F.grid_sample(
        x,
        grid.expand(x.shape[0], -1, -1, -1),
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )


def _unwarp_fov(prob: Tensor, scale_step: int, reference: Tensor) -> Tensor:
    if scale_step == 0:
        return prob
    h, w = prob.shape[-2:]
    _, valid = _fov_grid(h, w, -scale_step, prob.device, prob.dtype)
    return torch.where(valid, _warp_fov(prob, -scale_step), reference)


class GeoLISA(nn.Module):
    """Frozen source segmenter plus a small trainable semantic anchor inducer."""

    def __init__(
        self,
        source_checkpoint: str,
        text_embeddings: Tensor,
        semantic_backend: str,
        sam_checkpoint: str | None,
        sam_image_size: int,
        epsilon: float,
        dgfa_layer: str = "layer2",
    ) -> None:
        super().__init__()
        self.segmenter = ResUnet(resnet="resnet34", num_classes=2, pretrained=False)
        checkpoint = torch.load(
            source_checkpoint, map_location="cpu", weights_only=True
        )
        self.segmenter.load_state_dict(checkpoint, strict=True)
        self.segmenter.eval()
        for parameter in self.segmenter.parameters():
            parameter.requires_grad_(False)

        self.dgfa_layer = dgfa_layer
        self.semantic_backend = semantic_backend
        if semantic_backend == "sam":
            if not sam_checkpoint:
                raise ValueError(
                    "--sam-checkpoint is required for --semantic-backend sam"
                )
            self.visual_encoder = SAMVisualEncoder(sam_checkpoint, sam_image_size)
            visual_dim = self.visual_encoder.output_dim
        elif semantic_backend == "source":
            self.visual_encoder = None
            visual_dim = 512
        else:
            raise ValueError(f"unknown semantic backend: {semantic_backend}")

        self.anchor_inducer = SemanticAnchorInducer(text_embeddings, visual_dim)
        self.epsilon = epsilon

    def train(self, mode: bool = True):
        super().train(mode)
        self.segmenter.eval()
        if self.visual_encoder is not None:
            self.visual_encoder.eval()
        return self

    def source_bn_statistics(self) -> tuple[Tensor, Tensor]:
        return encoder_bn_statistics(self.segmenter, self.dgfa_layer)

    @torch.no_grad()
    def extract_visual_features(self, images: Tensor) -> Tensor:
        if self.visual_encoder is None:
            bottleneck, _ = self.segmenter.res(images)
            return bottleneck
        return self.visual_encoder(images)

    def forward(
        self,
        images: Tensor,
        visual_features: Tensor | None = None,
        use_text: bool = True,
        bn_mix: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if visual_features is None:
            visual_features = self.extract_visual_features(images)
        anchor, semantic_loss = self.anchor_inducer(
            visual_features, images.shape[-2:], use_text=use_text
        )
        # Eq. (4): additive semantic modulation \tilde{x}_i^t = x_i^t + \varepsilon A_i.
        modulated = images + self.epsilon * anchor
        logits, geometry, penultimate = source_forward(
            self.segmenter,
            modulated,
            dgfa_layer=self.dgfa_layer,
            bn_mix=bn_mix,
        )
        return logits, geometry, penultimate, semantic_loss

    @torch.no_grad()
    def predict_probabilities(
        self,
        images: Tensor,
        visual_features: Tensor | None = None,
        use_text: bool = True,
        bn_mix: float = 0.0,
        tta_views: int = 6,
        tta_temp: float = 32.0,
    ) -> Tensor:
        """Predict OD/OC probabilities on the semantic-modulated target image."""
        if visual_features is None:
            visual_features = self.extract_visual_features(images)
        anchor, _ = self.anchor_inducer(
            visual_features, images.shape[-2:], use_text=use_text
        )
        modulated = images + self.epsilon * anchor
        if tta_views <= 1:
            logits, _, _ = source_forward(
                self.segmenter,
                modulated,
                dgfa_layer=self.dgfa_layer,
                bn_mix=bn_mix,
            )
            return logits.sigmoid()

        scales = (0, -1, 1)
        bsz = modulated.shape[0]
        views: list[Tensor] = []
        for scale_step in scales:
            scaled = _warp_fov(modulated, scale_step)
            views.append(scaled)
            views.append(scaled.flip(3))
        num_views = len(views)
        raw_logits, _, _ = source_forward(
            self.segmenter,
            torch.cat(views, dim=0),
            dgfa_layer=self.dgfa_layer,
            bn_mix=bn_mix,
        )
        _, out_ch, out_h, out_w = raw_logits.shape
        raw_probs = raw_logits.sigmoid().reshape(
            num_views, bsz, out_ch, out_h, out_w
        )
        probs_f32 = raw_probs.float()
        hard = (probs_f32 >= 0.5).to(torch.float32)
        numer = (probs_f32 * hard).sum(dim=(3, 4)) * 2.0
        denom = probs_f32.sum(dim=(3, 4)) + hard.sum(dim=(3, 4)) + 1e-8
        view_conf = (numer / denom).mean(dim=-1)  # [V, B]

        p0 = raw_probs[0]
        p1 = raw_probs[1].flip(3)
        aligned = [p0, p1]
        for idx, scale_step in enumerate(scales[1:], start=1):
            aligned.append(_unwarp_fov(raw_probs[2 * idx], scale_step, p0))
            aligned.append(
                _unwarp_fov(raw_probs[2 * idx + 1].flip(3), scale_step, p1)
            )
        stacked = torch.stack(aligned, dim=0)  # [V, B, C, H, W]
        if tta_temp <= 0.0:
            best = view_conf.argmax(dim=0)
            batch_idx = torch.arange(bsz, device=stacked.device)
            return stacked[best, batch_idx]
        shifted = (view_conf - view_conf.max(dim=0, keepdim=True).values) * min(
            float(tta_temp), 1e4
        )
        weights = torch.softmax(shifted, dim=0).to(dtype=stacked.dtype)
        return (stacked * weights[:, :, None, None, None]).sum(dim=0)


@torch.no_grad()
def warm_up_prior(
    model: GeoLISA,
    prior: SlicedWassersteinPrior,
    loader: DataLoader,
    device: torch.device,
) -> None:
    model.eval()
    for batch in tqdm(loader, desc="source DGFA warm-up", ncols=90):
        images = torch.from_numpy(batch["data"]).float().to(device)
        _, features, _ = source_forward(
            model.segmenter, images, dgfa_layer=model.dgfa_layer, bn_mix=0.0
        )
        prior.update(features)


def _json_safe_float(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def summarize_metrics(values: dict[str, list[float]]) -> dict[str, float | None]:
    summary: dict[str, float | None] = {}
    for name, items in values.items():
        finite = [float(x) for x in items if math.isfinite(float(x))]
        summary[name] = float(np.mean(finite)) if finite else None
    return summary


def count_valid_metrics(values: dict[str, list[float]]) -> dict[str, int]:
    return {
        name: sum(1 for x in items if math.isfinite(float(x)))
        for name, items in values.items()
    }


def average_domain_summaries(
    domain_results: dict[str, dict], keys: list[str]
) -> tuple[dict[str, float | None], dict[str, int]]:
    """Macro-average metrics equally across target domains."""
    averaged: dict[str, float | None] = {}
    valid_domains: dict[str, int] = {}
    for key in keys:
        vals = [
            domain_data["metrics"].get(key)
            for domain_data in domain_results.values()
            if domain_data.get("metrics")
            and domain_data["metrics"].get(key) is not None
        ]
        valid_domains[key] = len(vals)
        averaged[key] = float(np.mean(vals)) if vals else None
    return averaged, valid_domains


def average_stream_summaries(
    domain_results: dict[str, dict], keys: list[str]
) -> tuple[dict[str, float | None], dict[str, int]]:
    """Sample-weighted average across the concatenated target stream (Table I)."""
    averaged: dict[str, float | None] = {}
    valid_samples: dict[str, int] = {}
    for key in keys:
        if key in ("mean_dice", "mean_assd"):
            continue
        weighted_sum = 0.0
        total_count = 0
        for domain_data in domain_results.values():
            metrics = domain_data.get("metrics") or {}
            val = metrics.get(key)
            if val is None:
                continue
            counts = domain_data.get("valid_metric_samples") or {}
            n = int(counts.get(key, 0))
            if n > 0:
                weighted_sum += float(val) * n
                total_count += n
        valid_samples[key] = total_count
        averaged[key] = (
            float(weighted_sum / total_count) if total_count > 0 else None
        )

    for mean_key, k1, k2 in (
        ("mean_dice", "disc_dice", "cup_dice"),
        ("mean_assd", "disc_assd", "cup_assd"),
    ):
        if mean_key not in keys:
            continue
        v1, v2 = averaged.get(k1), averaged.get(k2)
        valid_samples[mean_key] = min(
            valid_samples.get(k1, 0), valid_samples.get(k2, 0)
        )
        if v1 is not None and v2 is not None:
            averaged[mean_key] = _json_safe_float((v1 + v2) / 2.0)
        else:
            averaged[mean_key] = None
    return averaged, valid_samples


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_manifest_sha256(dataset) -> str:
    if isinstance(dataset, Subset):
        base = dataset.dataset
        rel_paths = [str(base.img_list[i]) for i in dataset.indices]
    else:
        rel_paths = [str(item) for item in dataset.img_list]
    return hashlib.sha256("\n".join(rel_paths).encode("utf-8")).hexdigest()


def _try_load_prior(
    prior: SlicedWassersteinPrior,
    prior_path: Path,
    device: torch.device,
    expected_meta: dict,
) -> bool:
    payload = torch.load(prior_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        return False
    meta = payload.get("metadata", {})
    for key in (
        "source_dataset",
        "source_manifest_sha256",
        "checkpoint_sha256",
        "feature_tap",
        "dgfa_channels",
        "projections",
        "quantiles",
        "image_size",
        "seed",
        "max_source_samples",
        "source_samples",
    ):
        if meta.get(key) != expected_meta.get(key):
            return False
    prior.load_state_dict(payload["state_dict"], strict=True)
    return prior.initialized


def run(config: argparse.Namespace) -> dict:
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    np.random.seed(config.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(config.device)
    text_embeddings = load_text_embeddings(config.text_embeddings, device)
    checkpoint = Path(config.model_root) / config.source_dataset / "last-Res_Unet.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"source checkpoint not found: {checkpoint}")
    checkpoint_sha256 = _sha256_file(checkpoint)

    model = GeoLISA(
        str(checkpoint),
        text_embeddings,
        config.semantic_backend,
        config.sam_checkpoint,
        config.sam_image_size,
        config.epsilon,
        dgfa_layer=config.dgfa_layer,
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if config.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            trainable,
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    else:
        optimizer = torch.optim.Adam(
            trainable,
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay,
        )
    trainable_count = sum(p.numel() for p in trainable)
    print(f"trainable parameters: {trainable_count:,} ({trainable_count / 1e6:.3f}M)")

    dgfa_channels, _ = DGFA_STAGE_SPECS[config.dgfa_layer]
    prior = SlicedWassersteinPrior(
        channels=dgfa_channels,
        num_projections=config.projections,
        num_quantiles=config.quantiles,
        seed=config.seed,
    ).to(device)
    source_loader = build_loader(
        config.dataset_root,
        [config.source_dataset],
        config.image_size,
        config.num_workers,
        config.max_source_samples,
    )
    prior_meta = {
        "source_dataset": config.source_dataset,
        "source_manifest_sha256": _source_manifest_sha256(source_loader.dataset),
        "checkpoint_sha256": checkpoint_sha256,
        "feature_tap": f"{config.dgfa_layer}_pre_bn",
        "dgfa_channels": dgfa_channels,
        "projections": config.projections,
        "quantiles": config.quantiles,
        "image_size": config.image_size,
        "seed": config.seed,
        "max_source_samples": config.max_source_samples,
        "source_samples": len(source_loader.dataset),
    }
    prior_path = Path(config.prior_path) if config.prior_path else None
    if (
        prior_path
        and prior_path.is_file()
        and _try_load_prior(prior, prior_path, device, prior_meta)
    ):
        print(f"loaded DGFA prior: {prior_path}")
    else:
        if prior_path and prior_path.is_file():
            print(f"rebuilding incompatible or legacy DGFA prior: {prior_path}")
        warm_up_prior(model, prior, source_loader, device)
        if prior_path and config.max_source_samples is None:
            prior_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": prior.state_dict(),
                    "metadata": prior_meta,
                },
                prior_path,
            )
            print(f"saved DGFA prior: {prior_path}")

    source_bn_mean, source_bn_var = model.source_bn_statistics()
    use_text = not config.no_text
    semantic_weight = 0.0 if config.no_text else config.semantic_weight

    metric_names = ["disc_dice", "disc_assd", "cup_dice", "cup_assd"]
    summary_keys = [*metric_names, "mean_dice", "mean_assd"]
    round_records: list[dict] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    adapt_start = time.perf_counter()

    sample_step = 0
    update_step = 0
    model.train()
    for round_index in range(1, config.rounds + 1):
        round_results: dict[str, dict] = {}
        for domain in config.target_datasets:
            loader = build_loader(
                config.dataset_root,
                [domain],
                config.image_size,
                config.num_workers,
                config.max_target_samples,
            )
            metrics: dict[str, list[float]] = defaultdict(list)
            losses: dict[str, list[float]] = defaultdict(list)
            desc = (
                f"adapt {domain}"
                if config.rounds == 1
                else f"round {round_index}/{config.rounds} adapt {domain}"
            )
            for batch in tqdm(loader, desc=desc, ncols=90):
                sample_step += 1
                bn_mix = vptta_bn_mix(sample_step, config.warm_n)
                images = torch.from_numpy(batch["data"]).float().to(device)
                visual_features = model.extract_visual_features(images)
                for _ in range(config.steps):
                    update_step += 1
                    current_lr = (
                        config.lr / math.sqrt(update_step)
                        if config.lr_decay == "sqrt"
                        else config.lr
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = current_lr

                    logits, geometry, penultimate, semantic_loss = model(
                        images,
                        visual_features=visual_features,
                        use_text=use_text,
                        bn_mix=bn_mix,
                    )
                    if config.no_pom:
                        pseudo = (
                            logits.detach().sigmoid().ge(config.gamma).to(logits.dtype)
                        )
                        reliable = torch.ones_like(pseudo)
                    else:
                        pseudo, reliable = refine_pseudo_labels(
                            logits,
                            penultimate,
                            confidence_threshold=config.gamma,
                            entropy_threshold=config.eta,
                        )
                    mce = masked_binary_cross_entropy(logits, pseudo, reliable)
                    geo, align, bn = prior.loss(
                        geometry,
                        source_mean=source_bn_mean,
                        source_variance=source_bn_var,
                        align_weight=config.align_weight,
                        bn_weight=config.bn_weight,
                    )
                    loss = (
                        mce
                        + config.alpha * geo
                        + semantic_weight * semantic_loss
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if config.grad_clip > 0.0:
                        nn.utils.clip_grad_norm_(trainable, config.grad_clip)
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    probs = model.predict_probabilities(
                        images,
                        visual_features=visual_features,
                        use_text=use_text,
                        bn_mix=bn_mix,
                        tta_views=config.tta_views,
                        tta_temp=config.tta_temp,
                    )
                model.train()

                raw_mask = batch.get("mask")
                if raw_mask is not None:
                    labels = torch.from_numpy(raw_mask).float()
                    sample_metrics = calculate_metrics(probs.cpu(), labels)
                    for name, value in zip(metric_names, sample_metrics):
                        metrics[name].extend(float(x) for x in value)

                if config.steps > 0:
                    losses["total"].append(float(loss.detach()))
                    losses["mce"].append(float(mce.detach()))
                    losses["geo"].append(float(geo.detach()))
                    losses["align"].append(float(align.detach()))
                    losses["bn"].append(float(bn.detach()))
                    losses["semantic"].append(float(semantic_loss.detach()))
                    losses["reliable_fraction"].append(float(reliable.mean().detach()))

            metric_summary = summarize_metrics(metrics)
            valid_counts = count_valid_metrics(metrics)
            if (
                metric_summary.get("disc_dice") is not None
                and metric_summary.get("cup_dice") is not None
            ):
                metric_summary["mean_dice"] = _json_safe_float(
                    (metric_summary["disc_dice"] + metric_summary["cup_dice"]) / 2.0
                )
            else:
                metric_summary["mean_dice"] = None
            if (
                metric_summary.get("disc_assd") is not None
                and metric_summary.get("cup_assd") is not None
            ):
                metric_summary["mean_assd"] = _json_safe_float(
                    (metric_summary["disc_assd"] + metric_summary["cup_assd"]) / 2.0
                )
            else:
                metric_summary["mean_assd"] = None

            round_results[domain] = {
                "samples": len(loader.dataset),
                "valid_metric_samples": valid_counts,
                "metrics": metric_summary,
                "losses": summarize_metrics(losses),
            }
            print(
                json.dumps(
                    {domain: round_results[domain]}, indent=2, allow_nan=False
                )
            )

        round_average, valid_domains = average_domain_summaries(
            round_results, summary_keys
        )
        stream_average, valid_stream_samples = average_stream_summaries(
            round_results, summary_keys
        )
        round_records.append(
            {
                "round": round_index,
                "target_stream_average": stream_average,
                "target_stream_valid_samples": valid_stream_samples,
                "target_average": round_average,
                "target_valid_domains": valid_domains,
                "domains": round_results,
            }
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    adaptation_seconds = round(time.perf_counter() - adapt_start, 3)

    final_round = round_records[-1]
    result = {
        "source_dataset": config.source_dataset,
        "target_datasets": config.target_datasets,
        "rounds_completed": config.rounds,
        "semantic_backend": config.semantic_backend,
        "trainable_parameters": trainable_count,
        "adaptation_seconds": adaptation_seconds,
        "optimizer": config.optimizer,
        "learning_rate": config.lr,
        "lr_decay": config.lr_decay,
        "grad_clip": config.grad_clip,
        "warm_n": config.warm_n,
        "tta_views": config.tta_views,
        "tta_temp": config.tta_temp,
        "adam_betas": [config.beta1, config.beta2],
        "weight_decay": config.weight_decay,
        "adaptation_steps_per_sample": config.steps,
        "dgfa_layer": config.dgfa_layer,
        "dgfa_projections": config.projections,
        "dgfa_quantiles": config.quantiles,
        "paper_hyperparameters": {
            "epsilon": config.epsilon,
            "gamma": config.gamma,
            "eta": config.eta,
            "alpha": config.alpha,
            "semantic_weight": semantic_weight,
            "num_prompts": int(text_embeddings.shape[0]),
            "sam_image_size": config.sam_image_size,
            "seed": config.seed,
            "use_text": use_text,
            "use_pom": not config.no_pom,
            "align_weight": config.align_weight,
            "bn_weight": config.bn_weight,
        },
        "target_stream_average": final_round["target_stream_average"],
        "target_stream_valid_samples": final_round["target_stream_valid_samples"],
        "target_average": final_round["target_average"],
        "target_valid_domains": final_round["target_valid_domains"],
        "results": final_round["domains"],
        "rounds": round_records,
    }
    output = Path(config.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"wrote results: {output}")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--model-root", default="models")
    parser.add_argument("--source-dataset", default="RIM_ONE_r3")
    parser.add_argument(
        "--target-datasets",
        nargs="+",
        default=["Drishti_GS"],
        help="Target stream in visit order, or 'all' for remaining A--E domains.",
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--text-embeddings", required=True)
    parser.add_argument("--semantic-backend", choices=["sam", "source"], default="sam")
    parser.add_argument("--sam-checkpoint")
    parser.add_argument("--sam-image-size", type=int, choices=[256, 1024], default=256)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="adam")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lr-decay", choices=["sqrt", "none"], default="sqrt")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warm-n", type=float, default=125.0)
    parser.add_argument("--tta-views", type=int, choices=[1, 6], default=6)
    parser.add_argument("--tta-temp", type=float, default=32.0)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.75)
    parser.add_argument("--eta", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--semantic-weight", type=float, default=1.0)
    parser.add_argument("--align-weight", type=float, default=1.0)
    parser.add_argument("--bn-weight", type=float, default=1.0)
    parser.add_argument("--no-text", action="store_true")
    parser.add_argument("--no-pom", action="store_true")
    parser.add_argument(
        "--dgfa-layer", choices=sorted(DGFA_STAGE_SPECS), default=None
    )
    parser.add_argument("--projections", type=int, default=64)
    parser.add_argument("--quantiles", type=int, default=None)
    parser.add_argument("--prior-path")
    parser.add_argument("--max-source-samples", type=int)
    parser.add_argument("--max-target-samples", type=int)
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--output", default="results/geolisa.json")
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    if args.steps < 0:
        parser.error("--steps must be >= 0")
    if args.image_size < 32 or args.image_size % 32 != 0:
        parser.error("--image-size must be a positive multiple of 32")
    if args.dgfa_layer is None:
        if args.quantiles is not None:
            matched = [
                stage
                for stage, (_, stride) in DGFA_STAGE_SPECS.items()
                if (args.image_size // stride) ** 2 == args.quantiles
            ]
            if not matched:
                parser.error(
                    f"--quantiles {args.quantiles} does not match any encoder stage "
                    f"spatial count for --image-size {args.image_size}"
                )
            args.dgfa_layer = matched[0]
        else:
            args.dgfa_layer = "layer2"
    _, stage_stride = DGFA_STAGE_SPECS[args.dgfa_layer]
    expected_ranks = (args.image_size // stage_stride) ** 2
    if args.quantiles is None:
        args.quantiles = expected_ranks
    elif args.quantiles != expected_ranks:
        parser.error(
            f"--quantiles must match {args.dgfa_layer} spatial count "
            f"{expected_ranks} for --image-size {args.image_size}"
        )
    if args.projections < 1:
        parser.error("--projections must be at least 1")
    if args.lr <= 0:
        parser.error("--lr must be > 0")
    if args.grad_clip < 0:
        parser.error("--grad-clip must be >= 0")
    if args.warm_n < 0 or not math.isfinite(args.warm_n):
        parser.error("--warm-n must be finite and >= 0")
    if args.tta_temp < 0 or not math.isfinite(args.tta_temp):
        parser.error("--tta-temp must be finite and >= 0")
    if not (0.0 < args.gamma < 1.0):
        parser.error("--gamma must lie strictly between 0 and 1")
    if args.eta <= 0:
        parser.error("--eta must be > 0")
    if args.max_source_samples is not None and args.max_source_samples < 1:
        parser.error("--max-source-samples must be >= 1")
    if args.max_target_samples is not None and args.max_target_samples < 1:
        parser.error("--max-target-samples must be >= 1")
    if args.target_datasets == ["all"]:
        args.target_datasets = [
            domain for domain in OPTIC_DOMAINS if domain != args.source_dataset
        ]
    if len(set(args.target_datasets)) != len(args.target_datasets):
        parser.error("--target-datasets must not contain duplicate domains")
    overlap = set(args.target_datasets) & {args.source_dataset}
    if overlap:
        parser.error(
            f"source domain cannot also be a target domain: {sorted(overlap)}"
        )
    return args


if __name__ == "__main__":
    run(parse_args())
