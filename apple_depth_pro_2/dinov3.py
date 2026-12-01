"""Pure-PyTorch DINOv3 EVA Vision Transformer components matching timm's state_dict layout,
wired directly into ComfyUI's native ops (`comfy.ops.manual_cast`) and attention
(`comfy.ldm.modules.attention.optimized_attention_for_device`).

Supports all four Depth Pro 2 sizes (S, B, L, H+ with SwiGLU) as well as the FOVHead
vanilla ViT blocks, with zero timm dependency.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import comfy.model_management as _mm
    import comfy.ops as _comfy_ops
    from comfy.ldm.modules.attention import optimized_attention_for_device as _opt_attn_for_device
except ImportError:
    _mm = None
    _comfy_ops = None
    _opt_attn_for_device = None


def default_ops():
    return _comfy_ops.manual_cast if _comfy_ops is not None else nn


def cast_param(param: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if _mm is not None:
        return _mm.cast_to_device(param, ref.device, ref.dtype)
    return param.to(device=ref.device, dtype=ref.dtype)


def _rope_rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rot_embed_half(x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
    """Apply concatenated [sin, cos] rotary embedding with rotate_half=True."""
    sin_emb, cos_emb = emb.chunk(2, dim=-1)
    return x * cos_emb + _rope_rotate_half(x) * sin_emb


class RotaryEmbeddingDinoV3(nn.Module):
    """DINOv3 2D RoPE matching timm.layers.pos_embed_sincos.RotaryEmbeddingDinoV3."""

    def __init__(self, dim: int = 64, temperature: float = 100.0, normalize_coords: str = "max"):
        super().__init__()
        self.dim = dim
        self.temperature = float(temperature)
        self.normalize_coords = normalize_coords
        half_dim = dim // 4
        exponents = 2.0 * torch.arange(half_dim, dtype=torch.float32) / (dim // 2)
        periods = self.temperature ** exponents
        self.register_buffer("periods", periods, persistent=False)

    def get_embed(self, shape: tuple[int, int], device: torch.device | None = None) -> torch.Tensor:
        H, W = shape
        dev = self.periods.device if device is None else device
        periods = self.periods.to(device=dev, dtype=torch.float32)

        coords_h = torch.arange(0.5, H, device=dev, dtype=torch.float32)
        coords_w = torch.arange(0.5, W, device=dev, dtype=torch.float32)
        if self.normalize_coords == "max":
            denom = float(max(H, W))
            coords_h = coords_h / denom
            coords_w = coords_w / denom
        elif self.normalize_coords == "min":
            denom = float(min(H, W))
            coords_h = coords_h / denom
            coords_w = coords_w / denom
        else:
            coords_h = coords_h / float(H)
            coords_w = coords_w / float(W)

        gh, gw = torch.meshgrid(coords_h, coords_w, indexing="ij")
        coords = 2.0 * torch.stack((gh, gw), dim=-1).flatten(0, 1) - 1.0  # (HW, 2)

        angles = 2.0 * math.pi * coords[:, :, None] / periods[None, None, :]
        angles = angles.flatten(1).tile(2)  # (HW, dim)
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)  # (HW, 2*dim)


class PatchEmbedNHWC(nn.Module):
    """Patch embedding matching timm's PatchEmbed(..., output_fmt=NHWC, dynamic_img_size=True)."""

    def __init__(self, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 384, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        self.patch_size = (patch_size, patch_size)
        self.proj = ops.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)  # (B, gh, gw, C)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        self.fc1 = ops.Linear(dim, hidden_dim, bias=True, dtype=dtype, device=device)
        self.act = nn.GELU()
        self.fc2 = ops.Linear(hidden_dim, dim, bias=True, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class SwiGLU(nn.Module):
    """SwiGLU MLP matching timm.layers.SwiGLU (used by DINOv3 ViT-H+)."""

    def __init__(self, dim: int, hidden_dim: int, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        self.fc1_g = ops.Linear(dim, hidden_dim, bias=True, dtype=dtype, device=device)
        self.fc1_x = ops.Linear(dim, hidden_dim, bias=True, dtype=dtype, device=device)
        self.act = nn.SiLU()
        self.fc2 = ops.Linear(hidden_dim, dim, bias=True, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1_g(x)) * self.fc1_x(x))


class EvaAttention(nn.Module):
    """DINOv3 EVA attention (bias-free QKV, rotate_half 2D RoPE on patch tokens)."""

    def __init__(self, dim: int, num_heads: int, num_prefix_tokens: int = 5, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_prefix_tokens = num_prefix_tokens
        self.qkv = ops.Linear(dim, dim * 3, bias=False, dtype=dtype, device=device)
        self.proj = ops.Linear(dim, dim, bias=True, dtype=dtype, device=device)

    def compute_qkv(self, y: torch.Tensor, rope: torch.Tensor | None, num_prefix: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, _ = y.shape
        q, k, v = self.qkv(y).reshape(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        if rope is not None:
            rope_emb = rope.to(device=q.device, dtype=torch.float32)
            if num_prefix > 0:
                q_rot = apply_rot_embed_half(q[:, :, num_prefix:].float(), rope_emb).to(v.dtype)
                k_rot = apply_rot_embed_half(k[:, :, num_prefix:].float(), rope_emb).to(v.dtype)
                q = torch.cat((q[:, :, :num_prefix], q_rot), dim=2)
                k = torch.cat((k[:, :, :num_prefix], k_rot), dim=2)
            else:
                q = apply_rot_embed_half(q.float(), rope_emb).to(v.dtype)
                k = apply_rot_embed_half(k.float(), rope_emb).to(v.dtype)
        return q, k, v

    def forward(self, y: torch.Tensor, rope: torch.Tensor | None = None, attn_fn=None) -> torch.Tensor:
        B, L, C = y.shape
        q, k, v = self.compute_qkv(y, rope, self.num_prefix_tokens)
        if attn_fn is not None:
            out = attn_fn(q, k, v, self.num_heads, skip_reshape=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, C)
        return self.proj(out)


class EvaBlock(nn.Module):
    """DINOv3 EVA transformer block (LayerNorm eps=1e-5, LayerScale gamma_1/gamma_2)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden: int,
        use_swiglu: bool = False,
        num_prefix_tokens: int = 5,
        dtype=None,
        device=None,
        operations=None,
    ):
        super().__init__()
        ops = operations or default_ops()
        self.norm1 = ops.LayerNorm(dim, eps=1e-5, dtype=dtype, device=device)
        self.attn = EvaAttention(dim, num_heads, num_prefix_tokens=num_prefix_tokens, dtype=dtype, device=device, operations=ops)
        self.gamma_1 = nn.Parameter(torch.empty(dim, dtype=dtype, device=device))
        self.norm2 = ops.LayerNorm(dim, eps=1e-5, dtype=dtype, device=device)
        if use_swiglu:
            self.mlp = SwiGLU(dim, mlp_hidden, dtype=dtype, device=device, operations=ops)
        else:
            self.mlp = Mlp(dim, mlp_hidden, dtype=dtype, device=device, operations=ops)
        self.gamma_2 = nn.Parameter(torch.empty(dim, dtype=dtype, device=device))

    def qkv_rope(self, x: torch.Tensor, rope: torch.Tensor | None, num_prefix: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.attn.compute_qkv(self.norm1(x), rope, num_prefix)

    def finish(self, x: torch.Tensor, attended: torch.Tensor) -> torch.Tensor:
        merged = attended.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        merged = self.attn.proj(merged)
        x = x + cast_param(self.gamma_1, x) * merged
        return x + cast_param(self.gamma_2, x) * self.mlp(self.norm2(x))

    def forward(self, x: torch.Tensor, rope: torch.Tensor | None = None, attn_fn=None) -> torch.Tensor:
        x = x + cast_param(self.gamma_1, x) * self.attn(self.norm1(x), rope=rope, attn_fn=attn_fn)
        return x + cast_param(self.gamma_2, x) * self.mlp(self.norm2(x))


class VanillaAttention(nn.Module):
    """Standard ViT attention with QKV bias (used in FOVHead)."""

    def __init__(self, dim: int, num_heads: int, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = ops.Linear(dim, dim * 3, bias=True, dtype=dtype, device=device)
        self.proj = ops.Linear(dim, dim, bias=True, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class VanillaViTBlock(nn.Module):
    """Vanilla ViT block matching timm.models.vision_transformer.Block (eps=1e-6, used in FOVHead)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or default_ops()
        self.norm1 = ops.LayerNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.attn = VanillaAttention(dim, num_heads, dtype=dtype, device=device, operations=ops)
        self.norm2 = ops.LayerNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), dtype=dtype, device=device, operations=ops)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class KVCache:
    """FIFO ring-buffer KV cache for unbuffered streaming cross-frame attention."""

    def __init__(self, window: int):
        self.window = window
        self.seen: dict[int, int] = {}
        self.prefix: dict[int, torch.Tensor] = {}
        self.kv: dict[int, torch.Tensor] = {}

    def update_prefix(self, idx: int, prefix: torch.Tensor) -> torch.Tensor:
        if idx not in self.prefix:
            self.seen[idx] = 0
            self.prefix[idx] = prefix.new_empty((self.window, *prefix.shape))
        seen = self.seen[idx]
        self.prefix[idx][seen % self.window] = prefix
        return self.prefix[idx][: min(seen + 1, self.window)].mean(dim=0)

    def update(
        self,
        idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        pooled_key: torch.Tensor,
        pooled_value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_prefix, num_patches = pooled_key.shape[2], key.shape[2]
        length = num_prefix + self.window * num_patches
        if idx not in self.kv:
            self.kv[idx] = key.new_empty((2, 1, key.shape[1], length, key.shape[3]))
        kv, seen = self.kv[idx], self.seen[idx]
        slot = seen % self.window
        rows = slice(num_prefix + slot * num_patches, num_prefix + (slot + 1) * num_patches)
        kv[0, :, :, rows], kv[1, :, :, rows] = key, value
        kv[0, :, :, :num_prefix], kv[1, :, :, :num_prefix] = pooled_key, pooled_value
        self.seen[idx] = seen + 1
        live = kv[:, :, :, : num_prefix + min(seen + 1, self.window) * num_patches]
        return live[0], live[1]


def attention_fn_for(device: torch.device):
    if _opt_attn_for_device is not None:
        return _opt_attn_for_device(device, mask=False, small_input=False)
    return None
