"""Native pure-PyTorch implementation of Apple Depth Pro 2 (encoder, DPT decoder, FoV estimator, streaming).

Architecture mirrors apple-aiml-research/ml-depth-pro-2 (Copyright (C) 2026 Apple Inc.)
with automatic model-size detection (S / B / L / H+) directly from the state dict, native
ComfyUI `comfy.ops.manual_cast` layers, and zero third-party dependencies.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov3 import (
    EvaBlock,
    KVCache,
    PatchEmbedNHWC,
    RotaryEmbeddingDinoV3,
    VanillaViTBlock,
    attention_fn_for,
    cast_param,
    default_ops,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_MULTIPLE = 32
MAX_FOV_ASPECT = 1.7778


@dataclass(frozen=True)
class DepthPro2Arch:
    name: str
    embed_dim: int
    depth: int
    num_heads: int
    mlp_hidden: int
    use_swiglu: bool
    num_reg_tokens: int
    reassembled_blocks: tuple[int, int, int, int]
    cross_frame_blocks: tuple[int, ...]
    dims_reassemble: tuple[int, int, int, int]
    dim_decoder: int
    has_fov: bool


# Known block tap / cross-frame schedules indexed by (embed_dim, depth)
_SCHEDULES: dict[tuple[int, int], tuple[str, tuple[int, int, int, int], tuple[int, ...]]] = {
    (384, 12): ("depthpro2-s", (2, 5, 8, 11), (5, 7, 9, 11)),
    (768, 12): ("depthpro2-b", (2, 5, 8, 11), (5, 7, 9, 11)),
    (1024, 24): ("depthpro2-l", (5, 11, 17, 23), (9, 11, 13, 15, 17, 19, 21, 23)),
    (1280, 32): ("depthpro2-h", (7, 15, 23, 31), (11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)),
}


def detect_arch_from_state_dict(sd: Mapping[str, torch.Tensor]) -> DepthPro2Arch:
    """Infer Depth Pro 2 variant (S / B / L / H+) and FoV presence directly from checkpoint tensors."""
    if "encoder.cls_token" not in sd:
        raise ValueError("Checkpoint does not look like a Depth Pro 2 model (missing 'encoder.cls_token').")
    embed_dim = int(sd["encoder.cls_token"].shape[-1])
    num_reg = int(sd["encoder.reg_token"].shape[1]) if "encoder.reg_token" in sd else 4

    block_prefix = "encoder.blocks."
    depth = 1 + max(int(k[len(block_prefix) :].split(".")[0]) for k in sd if k.startswith(block_prefix))
    use_swiglu = f"{block_prefix}0.mlp.fc1_g.weight" in sd
    mlp_key = f"{block_prefix}0.mlp.fc1_g.weight" if use_swiglu else f"{block_prefix}0.mlp.fc1.weight"
    mlp_hidden = int(sd[mlp_key].shape[0])
    num_heads = embed_dim // 64

    dims_reassemble = tuple(int(sd[f"encoder.reassemble.{i}.0.weight"].shape[0]) for i in range(4))
    dim_decoder = int(sd["decoder.convs.0.weight"].shape[0])
    has_fov = any(k.startswith("fov.") for k in sd)

    if (embed_dim, depth) not in _SCHEDULES:
        raise ValueError(f"Unsupported Depth Pro 2 architecture: embed_dim={embed_dim}, depth={depth}.")
    name, reassembled_blocks, cross_frame_blocks = _SCHEDULES[(embed_dim, depth)]

    return DepthPro2Arch(
        name=name,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_hidden=mlp_hidden,
        use_swiglu=use_swiglu,
        num_reg_tokens=num_reg,
        reassembled_blocks=reassembled_blocks,
        cross_frame_blocks=cross_frame_blocks,
        dims_reassemble=dims_reassemble,
        dim_decoder=dim_decoder,
        has_fov=has_fov,
    )


# ---------------------------------------------------------------------------
# Multi-view DINOv3 encoder
# ---------------------------------------------------------------------------


class MultiViewEncoder(nn.Module):
    def __init__(self, arch: DepthPro2Arch, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        self.embed_dim = arch.embed_dim
        self.patch_size = 16
        self.num_prefix_tokens = 1 + arch.num_reg_tokens
        self.reassembled_blocks = arch.reassembled_blocks
        self.cross_frame_blocks = frozenset(arch.cross_frame_blocks)

        self.patch_embed = PatchEmbedNHWC(16, 3, arch.embed_dim, dtype=dtype, device=device, operations=ops)
        self.cls_token = nn.Parameter(torch.empty(1, 1, arch.embed_dim, dtype=dtype, device=device))
        self.reg_token = nn.Parameter(torch.empty(1, arch.num_reg_tokens, arch.embed_dim, dtype=dtype, device=device))
        self.rope = RotaryEmbeddingDinoV3(dim=arch.embed_dim // arch.num_heads, temperature=100.0, normalize_coords="max")
        self.blocks = nn.ModuleList(
            [
                EvaBlock(
                    dim=arch.embed_dim,
                    num_heads=arch.num_heads,
                    mlp_hidden=arch.mlp_hidden,
                    use_swiglu=arch.use_swiglu,
                    num_prefix_tokens=self.num_prefix_tokens,
                    dtype=dtype,
                    device=device,
                    operations=ops,
                )
                for _ in range(arch.depth)
            ]
        )

        d = arch.embed_dim
        r = arch.dims_reassemble
        self.reassemble = nn.ModuleList(
            [
                nn.Sequential(
                    ops.Conv2d(d, r[0], kernel_size=1, dtype=dtype, device=device),
                    ops.ConvTranspose2d(r[0], r[0], kernel_size=4, stride=4, dtype=dtype, device=device),
                ),
                nn.Sequential(
                    ops.Conv2d(d, r[1], kernel_size=1, dtype=dtype, device=device),
                    ops.ConvTranspose2d(r[1], r[1], kernel_size=2, stride=2, dtype=dtype, device=device),
                ),
                nn.Sequential(ops.Conv2d(d, r[2], kernel_size=1, dtype=dtype, device=device)),
                nn.Sequential(
                    ops.Conv2d(d, r[3], kernel_size=1, dtype=dtype, device=device),
                    ops.Conv2d(r[3], r[3], kernel_size=3, stride=2, padding=1, dtype=dtype, device=device),
                ),
            ]
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(1, 2)
        T = tokens.shape[0]
        cls = cast_param(self.cls_token, tokens).expand(T, -1, -1)
        reg = cast_param(self.reg_token, tokens).expand(T, -1, -1)
        return torch.cat((cls, reg, tokens), dim=1)

    def _cross_frame_attention(self, block: EvaBlock, tokens: torch.Tensor, rope: torch.Tensor, attn_fn) -> torch.Tensor:
        T, _, C = tokens.shape
        npt = self.num_prefix_tokens
        prefix, patches = tokens[:, :npt], tokens[:, npt:]
        x = torch.cat((prefix.mean(dim=0, keepdim=True), patches.reshape(1, -1, C)), dim=1)
        rope_all = rope.repeat(T, *(1,) * (rope.ndim - 1))
        x = block(x, rope=rope_all, attn_fn=attn_fn)
        return torch.cat((prefix, x[:, npt:].reshape(T, -1, C)), dim=1)

    def _cached_cross_frame_attention(self, idx: int, tokens: torch.Tensor, rope: torch.Tensor, cache: KVCache) -> torch.Tensor:
        block = self.blocks[idx]
        npt = self.num_prefix_tokens
        prefix, patches = tokens[:, :npt], tokens[:, npt:]
        q, k, v = block.qkv_rope(patches, rope, 0)
        pooled = cache.update_prefix(idx, prefix)
        _, pk, pv = block.qkv_rope(pooled, None, npt)
        keys, values = cache.update(idx, k, v, pk, pv)
        attended = F.scaled_dot_product_attention(q, keys, values)
        return torch.cat((prefix, block.finish(patches, attended)), dim=1)

    def encode(self, x: torch.Tensor, cache: KVCache | None = None) -> tuple[list[torch.Tensor], tuple[int, int]]:
        grid_size = (x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size)
        rope = self.rope.get_embed(grid_size, device=x.device)
        attn_fn = attention_fn_for(x.device)

        tokens = self.embed(x)
        features: list[torch.Tensor] = []
        for idx, block in enumerate(self.blocks):
            if idx not in self.cross_frame_blocks:
                tokens = block(tokens, rope=rope, attn_fn=attn_fn)
            elif cache is None:
                tokens = self._cross_frame_attention(block, tokens, rope, attn_fn)
            else:
                tokens = self._cached_cross_frame_attention(idx, tokens, rope, cache)
            if idx in self.reassembled_blocks:
                features.append(tokens[:, self.num_prefix_tokens :])
        return features, grid_size

    def reassemble_tokens(self, features: Sequence[torch.Tensor], grid_size: tuple[int, int]) -> list[torch.Tensor]:
        T = features[0].shape[0]
        return [
            layer(feat.transpose(1, 2).reshape(T, -1, *grid_size).contiguous())
            for layer, feat in zip(self.reassemble, features)
        ]


# ---------------------------------------------------------------------------
# DPT decoder & inverse-depth head
# ---------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    def __init__(self, residual: nn.Module):
        super().__init__()
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.residual(x)


class FeatureFusionBlock2d(nn.Module):
    def __init__(self, dim: int, with_skip: bool, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        if with_skip:
            self.resnet1 = self._resblock(dim, dtype, device, ops)
        self.resnet2 = self._resblock(dim, dtype, device, ops)
        self.deconv = ops.ConvTranspose2d(dim, dim, kernel_size=2, stride=2, bias=False, dtype=dtype, device=device)
        self.out_conv = ops.Conv2d(dim, dim, kernel_size=1, dtype=dtype, device=device)

    @staticmethod
    def _resblock(dim: int, dtype, device, ops) -> ResidualBlock:
        return ResidualBlock(
            nn.Sequential(
                nn.ReLU(),
                ops.Conv2d(dim, dim, kernel_size=3, padding=1, dtype=dtype, device=device),
                nn.ReLU(),
                ops.Conv2d(dim, dim, kernel_size=3, padding=1, dtype=dtype, device=device),
            )
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None:
            x = x + self.resnet1(skip)
        x = self.resnet2(x)
        x = self.deconv(x)
        return self.out_conv(x)


class DPTDecoder(nn.Module):
    def __init__(self, dims_reassemble: Sequence[int], dim_decoder: int, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        self.dim_out = dim_decoder
        n = len(dims_reassemble)
        self.convs = nn.ModuleList(
            [ops.Conv2d(dim, dim_decoder, kernel_size=3, padding=1, bias=False, dtype=dtype, device=device) for dim in dims_reassemble]
        )
        self.fusions = nn.ModuleList(
            [FeatureFusionBlock2d(dim_decoder, with_skip=(i < n - 1), dtype=dtype, device=device, operations=ops) for i in range(n)]
        )

    def forward(self, encodings: Sequence[torch.Tensor]) -> torch.Tensor:
        features = self.fusions[-1](self.convs[-1](encodings[-1]))
        for i in range(len(encodings) - 2, -1, -1):
            features = self.fusions[i](features, self.convs[i](encodings[i]))
        return features


def create_inverse_depth_head(dim_in: int, dtype=None, device=None, operations=None) -> nn.Sequential:
    ops = operations or default_ops()
    return nn.Sequential(
        ops.Conv2d(dim_in, dim_in // 2, kernel_size=3, padding=1, dtype=dtype, device=device),
        ops.ConvTranspose2d(dim_in // 2, dim_in // 2, kernel_size=2, stride=2, dtype=dtype, device=device),
        ops.Conv2d(dim_in // 2, 32, kernel_size=3, padding=1, dtype=dtype, device=device),
        nn.ReLU(True),
        ops.Conv2d(32, 1, kernel_size=1, dtype=dtype, device=device),
        nn.ReLU(),
    )


# ---------------------------------------------------------------------------
# Field-of-view estimator (DINOv3 ViT-S/16 + FOVHead)
# ---------------------------------------------------------------------------


def _sincos_2d(gh: int, gw: int, dim: int, device: torch.device) -> torch.Tensor:
    g = max(gh, gw)
    ys = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5 - gh / 2.0) / g
    xs = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5 - gw / 2.0) / g
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    freq = torch.pi * (2.0 ** torch.linspace(0.0, 7.0, dim // 4, device=device, dtype=torch.float32))
    return torch.cat([fn(c.reshape(-1, 1) * freq) for c in (yy, xx) for fn in (torch.sin, torch.cos)], dim=-1)


def median_focal_length_px(fov_deg: torch.Tensor, height: int, width: int) -> torch.Tensor:
    hfov_deg, vfov_deg = fov_deg.median(dim=0).values
    if width < height:
        return 0.5 * width / torch.tan(torch.deg2rad(hfov_deg) / 2.0)
    return 0.5 * height / torch.tan(torch.deg2rad(vfov_deg) / 2.0)


def crop_angles_to_full(angles: torch.Tensor, crop_hw: tuple[float, float], full_hw: tuple[float, float]) -> torch.Tensor:
    (ch, cw), (h, w) = crop_hw, full_hw
    a = torch.deg2rad(angles.float())
    fx = (cw / 2.0) / torch.tan(a[..., 0] / 2.0)
    fy = (ch / 2.0) / torch.tan(a[..., 1] / 2.0)
    out = torch.stack((2.0 * torch.atan((w / 2.0) / fx), 2.0 * torch.atan((h / 2.0) / fy)), dim=-1)
    return torch.rad2deg(out).to(angles.dtype)


class FOVHead(nn.Module):
    def __init__(
        self,
        embed_dim: int = 384,
        num_taps: int = 4,
        num_prefix: int = 5,
        dim: int = 248,
        depth: int = 2,
        heads: int = 4,
        pool_stride: int = 2,
        dtype=None,
        device=None,
        operations=None,
    ):
        super().__init__()
        ops = operations or default_ops()
        self.embed_dim = embed_dim
        self.num_prefix = num_prefix
        self.dim = dim
        self.pool_stride = pool_stride
        self.tap_norms = nn.ModuleList([ops.LayerNorm(embed_dim, eps=1e-5, dtype=dtype, device=device) for _ in range(num_taps)])
        self.proj = ops.Linear(embed_dim * num_taps, dim, dtype=dtype, device=device)
        self.query = nn.Parameter(torch.empty(1, 1, dim, dtype=dtype, device=device))
        self.prefix_embed = nn.Parameter(torch.empty(1, num_prefix, dim, dtype=dtype, device=device))
        self.blocks = nn.ModuleList([VanillaViTBlock(dim, heads, mlp_ratio=4.0, dtype=dtype, device=device, operations=ops) for _ in range(depth)])
        self.norm = ops.LayerNorm(dim, eps=1e-5, dtype=dtype, device=device)
        self.out = ops.Linear(dim, 2, dtype=dtype, device=device)

    def forward(self, tokens: torch.Tensor, grid_size: tuple[int, int]) -> torch.Tensor:
        T = tokens.shape[0]
        gh, gw = grid_size
        taps = tokens.float().split(self.embed_dim, dim=-1)
        x = self.proj(torch.cat([norm(t) for norm, t in zip(self.tap_norms, taps)], dim=-1))
        prefix, x = x[:, : self.num_prefix], x[:, self.num_prefix :]
        x = x.transpose(1, 2).reshape(T, self.dim, gh, gw)
        x = F.avg_pool2d(x, self.pool_stride, ceil_mode=True)
        x = x.flatten(2).transpose(1, 2) + _sincos_2d(x.shape[-2], x.shape[-1], self.dim, x.device)
        query = cast_param(self.query, x).expand(T, -1, -1)
        pref_emb = cast_param(self.prefix_embed, x)
        x = torch.cat((query, prefix + pref_emb, x), dim=1)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x[:, 0]))


class FOVEstimator(nn.Module):
    max_short_side = 512
    min_fov_deg = 1.0
    max_fov_deg = 179.0
    tapped_blocks = frozenset((2, 5, 8, 11))
    cross_frame_blocks = frozenset((5, 7, 9, 11))

    def __init__(self, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        self.num_prefix_tokens = 5
        trunk = nn.Module()
        trunk.patch_embed = PatchEmbedNHWC(16, 3, 384, dtype=dtype, device=device, operations=ops)
        trunk.cls_token = nn.Parameter(torch.empty(1, 1, 384, dtype=dtype, device=device))
        trunk.reg_token = nn.Parameter(torch.empty(1, 4, 384, dtype=dtype, device=device))
        trunk.rope = RotaryEmbeddingDinoV3(dim=64, temperature=100.0, normalize_coords="max")
        trunk.blocks = nn.ModuleList(
            [
                EvaBlock(dim=384, num_heads=6, mlp_hidden=1536, use_swiglu=False, num_prefix_tokens=5, dtype=dtype, device=device, operations=ops)
                for _ in range(12)
            ]
        )
        self.trunk = trunk
        self.head = FOVHead(embed_dim=384, num_prefix=5, dtype=dtype, device=device, operations=ops)

    def input_size(self, height: int, width: int) -> tuple[int, int]:
        short = max(32, min(self.max_short_side, (min(height, width) // 32) * 32))
        scale = short / float(min(height, width))
        return max(32, round(height * scale / 32) * 32), max(32, round(width * scale / 32) * 32)

    def resize(self, x: torch.Tensor) -> torch.Tensor:
        new_h, new_w = self.input_size(x.shape[-2], x.shape[-1])
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", antialias=True)
        lo, hi = min(new_h, new_w), max(new_h, new_w)
        if hi <= MAX_FOV_ASPECT * lo:
            return x
        keep = max(32, (int(MAX_FOV_ASPECT * lo) // 32) * 32)
        off = (hi - keep) // 2
        return x[..., off : off + keep] if new_w > new_h else x[..., off : off + keep, :]

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        trunk = self.trunk
        grid_size = (x.shape[-2] // 16, x.shape[-1] // 16)
        rope = trunk.rope.get_embed(grid_size, device=x.device)
        attn_fn = attention_fn_for(x.device)

        tokens = trunk.patch_embed(x).flatten(1, 2)
        T = tokens.shape[0]
        cls = cast_param(trunk.cls_token, tokens).expand(T, -1, -1)
        reg = cast_param(trunk.reg_token, tokens).expand(T, -1, -1)
        tokens = torch.cat((cls, reg, tokens), dim=1)
        npt = self.num_prefix_tokens
        taps: list[torch.Tensor] = []
        for idx, block in enumerate(trunk.blocks):
            out = block(tokens, rope=rope, attn_fn=attn_fn)
            if idx in self.cross_frame_blocks:
                out = torch.cat((tokens[:, :npt], out[:, npt:]), dim=1)
            tokens = out
            if idx in self.tapped_blocks:
                taps.append(tokens)
        return torch.cat(taps, dim=-1), grid_size

    def forward(self, x: torch.Tensor, compute_dtype: torch.dtype | None = None) -> torch.Tensor:
        height, width = x.shape[-2], x.shape[-1]
        y = self.resize(x.float())
        if compute_dtype is not None:
            y_in = y.to(dtype=compute_dtype)
        else:
            y_in = y
        tokens, grid_size = self.encode(y_in)
        logits = self.head(tokens, grid_size)
        fov_deg = self.min_fov_deg + torch.sigmoid(logits) * (self.max_fov_deg - self.min_fov_deg)
        full_h, full_w = self.input_size(height, width)
        crop_h, crop_w = y.shape[-2], y.shape[-1]
        if (crop_h, crop_w) == (full_h, full_w):
            return fov_deg
        crop_in_source = (crop_h * height / float(full_h), crop_w * width / float(full_w))
        return crop_angles_to_full(fov_deg, crop_in_source, (height, width))

    def focal_length_px(self, x: torch.Tensor, compute_dtype: torch.dtype | None = None) -> torch.Tensor:
        return median_focal_length_px(self.forward(x, compute_dtype=compute_dtype), x.shape[-2], x.shape[-1])


# ---------------------------------------------------------------------------
# Full DepthPro2 network + buffered / unbuffered temporal streaming
# ---------------------------------------------------------------------------


def blend_ramp(length: int, like: torch.Tensor) -> torch.Tensor:
    return torch.linspace(1.0, 0.0, length + 2, device=like.device, dtype=like.dtype)[1:-1].view(-1, 1, 1)


class DepthPro2(nn.Module):
    def __init__(self, arch: DepthPro2Arch, with_fov: bool | None = None, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        self.arch = arch
        self.encoder = MultiViewEncoder(arch, dtype=dtype, device=device, operations=ops)
        self.decoder = DPTDecoder(arch.dims_reassemble, arch.dim_decoder, dtype=dtype, device=device, operations=ops)
        self.head = create_inverse_depth_head(self.decoder.dim_out, dtype=dtype, device=device, operations=ops)
        use_fov = arch.has_fov if with_fov is None else with_fov
        self.fov: FOVEstimator | None = FOVEstimator(dtype=dtype, device=device, operations=ops) if use_fov else None

    def decode_frame(self, features: Sequence[torch.Tensor], grid_size: tuple[int, int]) -> torch.Tensor:
        decoded = self.decoder(self.encoder.reassemble_tokens(features, grid_size))
        return self.head(decoded.float())

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, compute_dtype: torch.dtype | None = None) -> torch.Tensor:
        x_in = x if compute_dtype is None else x.to(dtype=compute_dtype)
        features, grid_size = self.encoder.encode(x_in, cache)
        inv_depths = []
        for frame in range(x_in.shape[0]):
            tokens = [f[frame : frame + 1] for f in features]
            inv_depths.append(self.decode_frame(tokens, grid_size))
        return torch.cat(inv_depths, dim=0)

    def predict_inverse_depth(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        compute_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        H, W = x.shape[-2], x.shape[-1]
        pad_h = -H % INPUT_MULTIPLE
        pad_w = -W % INPUT_MULTIPLE
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        return self.forward(x, cache=cache, compute_dtype=compute_dtype)[:, 0, :H, :W]


class DepthStream:
    """Temporally consistent video depth stream (buffered overlapping windows or unbuffered KV-cache)."""

    def __init__(
        self,
        model: DepthPro2,
        window: int = 16,
        overlap: int = 4,
        f_px: float | torch.Tensor | None = None,
        mode: str = "buffered",
        compute_dtype: torch.dtype | None = None,
    ):
        if mode not in ("buffered", "unbuffered"):
            raise ValueError(f"mode must be 'buffered' or 'unbuffered', got {mode!r}.")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}.")
        if mode == "buffered" and not (0 <= overlap < window):
            raise ValueError(f"overlap must be in [0, window - 1], got {overlap} for window={window}.")

        self.model = model
        self.window = window
        self.compute_dtype = compute_dtype
        self._f_px = None if f_px is None else torch.as_tensor(f_px, dtype=torch.float32).squeeze()
        self._fovs: list[torch.Tensor] = []
        self._cache = KVCache(window) if mode == "unbuffered" else None
        self._clip = window if self._cache is None else 1
        self._overlap = overlap if self._cache is None else 0
        self._frames: deque[torch.Tensor] = deque(maxlen=self._clip)
        self._held: list[torch.Tensor] = []
        self._new = 0

    def step(self, frame: torch.Tensor) -> list[dict[str, torch.Tensor | None]]:
        self._frames.append(frame)
        self._new += 1
        if len(self._held) + self._new < self._clip:
            return []
        return self._predict(len(self._frames), keep=self._overlap)

    def flush(self) -> list[dict[str, torch.Tensor | None]]:
        if not self._new:
            return self._emit(len(self._held), self._f_px)
        return self._predict(len(self._frames) if self._overlap else self._new, keep=0)

    def _predict(self, length: int, keep: int) -> list[dict[str, torch.Tensor | None]]:
        frames = list(self._frames)[-length:]
        inv = self.model.predict_inverse_depth(torch.stack(frames), cache=self._cache, compute_dtype=self.compute_dtype)
        f_px = self._focal_length(frames)
        inv = inv[length - len(self._held) - self._new :]
        held, self._new = len(self._held), 0
        if held:
            prev = torch.stack(self._held)
            ramp = blend_ramp(held, prev)
            self._held = list(ramp * prev + (1.0 - ramp) * inv[:held])
        self._held += list(inv[held:])
        return self._emit(len(self._held) - keep, f_px)

    def _focal_length(self, frames: list[torch.Tensor]) -> torch.Tensor | None:
        if self._f_px is not None or self.model.fov is None:
            return self._f_px
        self._fovs.append(self.model.fov(torch.stack(frames), compute_dtype=self.compute_dtype))
        fovs = torch.cat(self._fovs, dim=0)
        f_px = median_focal_length_px(fovs, frames[0].shape[-2], frames[0].shape[-1])
        if len(fovs) >= self.window:
            self._f_px = f_px
        return f_px

    def _emit(self, count: int, f_px: torch.Tensor | None) -> list[dict[str, torch.Tensor | None]]:
        done, self._held = self._held[:count], self._held[count:]
        if f_px is not None and done:
            f_px = f_px.to(done[0].device)
        return [
            {
                "inverse_depth": inv,
                "depth": None if f_px is None else f_px / (inv.shape[-1] * inv),
                "focallength_px": f_px,
            }
            for inv in done
        ]
