"""Language-induced, input-dependent semantic anchor for GeoLISA."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class NormActDepthwiseConv(nn.Module):
    """NORM-ACT-CONV block with BatchNorm, GELU, and depthwise-separable conv."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(in_channels, track_running_stats=False),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels),
            nn.Conv2d(in_channels, out_channels, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class SemanticAnchorInducer(nn.Module):
    """Expand BioMedCLIP semantics and frozen visual features into an anchor.

    Follows Eqs. (2)--(5) of the paper:
    - A frozen linear projection of global SAM features supplies the initial
      image-dependent values of the learnable inducing vectors ``phi_t``.
    - The cosine alignment objective ``L_p`` (Eq. 3) updates only the paired
      inducing vector row ``phi_t^{(i)}``, with zero gradient to the decoder or
      unpaired rows.
    - ``D_{phi_d}`` projects the fused semantic-inducing representation onto a
      non-constant coarse spatial grid and expands it via four [BN-GELU-DSC]
      blocks followed by one [BN-GELU-Conv] output block (~0.06M trainable
      parameters).
    """

    def __init__(
        self,
        text_embeddings: Tensor,
        visual_dim: int,
        hidden_dim: int = 26,
        grid_size: int = 2,
    ) -> None:
        super().__init__()
        if (
            text_embeddings.ndim != 2
            or text_embeddings.shape[0] < 1
            or text_embeddings.shape[1] != 512
        ):
            raise ValueError(
                "text embeddings must have shape [num_prompts >= 1, 512]"
            )
        if not torch.isfinite(text_embeddings).all():
            raise ValueError("text embeddings must contain only finite values")
        norms = torch.linalg.vector_norm(text_embeddings.float(), dim=-1)
        if torch.any(norms <= 1e-8):
            raise ValueError("text embeddings must have non-zero norm per prompt")
        self.register_buffer(
            "text_embeddings", F.normalize(text_embeddings.float(), dim=-1)
        )
        self.hidden_dim = hidden_dim
        self.grid_size = grid_size

        # Fixed linear projection of frozen global visual features supplying
        # the initial values of the learnable inducing vectors (Section III-B).
        self.visual_projector = nn.Linear(visual_dim, 512, bias=False)
        generator = torch.Generator().manual_seed(0)
        proj_init = torch.randn(512, visual_dim, generator=generator)
        proj_init, _ = torch.linalg.qr(proj_init, mode="reduced")
        with torch.no_grad():
            if proj_init.shape == (512, visual_dim):
                self.visual_projector.weight.copy_(proj_init)
            else:
                self.visual_projector.weight.copy_(proj_init.T[:512, :visual_dim])
        self.visual_projector.weight.requires_grad_(False)

        # Persistent learnable inducing vectors phi_t in R^{K x 512}, carried
        # across domains and rounds during continual adaptation.
        self.inducing_vectors = nn.Parameter(
            torch.zeros(text_embeddings.shape[0], 512)
        )
        self.to_seed = nn.Linear(512, hidden_dim * grid_size * grid_size)

        # Four [BN-GELU-DSC] blocks followed by the standard output conv block.
        channels = [hidden_dim, 32, 24, 16, 8]
        self.blocks = nn.ModuleList(
            [
                NormActDepthwiseConv(channels[i], channels[i + 1])
                for i in range(len(channels) - 1)
            ]
        )
        self.output = nn.Sequential(
            nn.BatchNorm2d(channels[-1], track_running_stats=False),
            nn.GELU(),
            nn.Conv2d(channels[-1], 3, 3, padding=1),
            nn.Tanh(),
        )
        # Near-zero initial output conv keeps the initial anchor close to zero
        # on the first frame while preserving non-zero backward gradients.
        out_gen = torch.Generator().manual_seed(1432)
        init_weight = torch.empty_like(self.output[2].weight).normal_(
            mean=0.0, std=1e-3, generator=out_gen
        )
        with torch.no_grad():
            self.output[2].weight.copy_(init_weight)
            self.output[2].bias.zero_()

    @property
    def prompt_offsets(self) -> nn.Parameter:
        return self.inducing_vectors

    def forward(
        self,
        visual_features: Tensor,
        output_size: tuple[int, int],
        use_text: bool = True,
    ) -> tuple[Tensor, Tensor]:
        pooled = visual_features.mean(dim=(-2, -1))
        with torch.no_grad():
            initial = F.normalize(self.visual_projector(pooled), dim=-1)
        inducing = initial.unsqueeze(1) + self.inducing_vectors.unsqueeze(0)

        if use_text:
            semantic = self.text_embeddings.unsqueeze(0).expand_as(inducing)
            # Eq. (3): cosine distance averaged over K prompts; updates only phi_t.
            cos_sim = F.cosine_similarity(inducing, semantic, dim=-1, eps=1e-8)
            alignment_loss = (1.0 - cos_sim).mean()
            fused = F.normalize(
                F.normalize(inducing, dim=-1) + semantic, dim=-1
            ).mean(dim=1)
        else:
            alignment_loss = inducing.new_zeros(())
            fused = F.normalize(inducing, dim=-1).mean(dim=1)

        seed = self.to_seed(fused).reshape(
            -1, self.hidden_dim, self.grid_size, self.grid_size
        )
        x = F.interpolate(
            seed, size=(32, 32), mode="bilinear", align_corners=False
        )
        for block in self.blocks:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            x = block(x)
        anchor = self.output(x)
        if anchor.shape[-2:] != output_size:
            anchor = F.interpolate(
                anchor, output_size, mode="bilinear", align_corners=False
            )
        return anchor, alignment_loss


class SAMVisualEncoder(nn.Module):
    """Frozen SAM ViT-B image encoder used by the paper's inducing vector."""

    def __init__(self, checkpoint: str, image_size: int = 256) -> None:
        super().__init__()
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint_path}")
        from anchor_inducer.models.segment_anything import sam_model_registry

        registry_key = "vit_b_256" if image_size == 256 else "vit_b_1024"
        sam = sam_model_registry[registry_key](checkpoint=str(checkpoint_path))
        self.image_encoder = sam.image_encoder.eval()
        self.image_size = image_size
        self.register_buffer("pixel_mean", sam.pixel_mean)
        self.register_buffer("pixel_std", sam.pixel_std)
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @property
    def output_dim(self) -> int:
        return 256

    @torch.no_grad()
    def forward(self, images: Tensor) -> Tensor:
        images = F.interpolate(
            images, (self.image_size, self.image_size), mode="bilinear", align_corners=False
        )
        images = (images * 255.0 - self.pixel_mean) / self.pixel_std
        return self.image_encoder(images)


def load_text_embeddings(path: str, device: torch.device) -> Tensor:
    value = torch.load(path, map_location=device, weights_only=True)
    if isinstance(value, dict):
        value = value["text_embeddings"]
    if not isinstance(value, Tensor):
        raise TypeError("text embedding file must contain a tensor")
    return value.to(device=device, dtype=torch.float32)
