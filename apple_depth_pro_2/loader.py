"""ComfyUI ModelPatcher loader and Depth Pro 2 image/video inference pipeline."""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import torch

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
import folder_paths

from .model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    DepthPro2,
    DepthStream,
    FOVEstimator,
    detect_arch_from_state_dict,
    median_focal_length_px,
)

logger = logging.getLogger("AppleDepthPro2")


def list_geometry_models() -> list[str]:
    """List model files in ComfyUI's built-in models/geometry_estimation folder."""
    return folder_paths.get_filename_list("geometry_estimation")


def resolve_checkpoint_path(model_name: str) -> str:
    """Resolve a geometry_estimation filename (or direct file path for CLI/tests)."""
    if os.path.isfile(model_name):
        return model_name
    return folder_paths.get_full_path_or_raise("geometry_estimation", model_name)


def _resolve_dtype(dtype_choice: str, device: torch.device) -> torch.dtype:
    if dtype_choice == "fp32":
        return torch.float32
    if dtype_choice == "bf16":
        return torch.bfloat16
    if dtype_choice == "fp16":
        return torch.float16
    # auto: bf16 on GPU (as trained & evaluated by Apple), fp16 if bf16 unsupported, fp32 on CPU
    if comfy.model_management.is_device_cpu(device):
        return torch.float32
    if comfy.model_management.should_use_bf16(device):
        return torch.bfloat16
    if comfy.model_management.should_use_fp16(device):
        return torch.float16
    return torch.float32


def focal_length_mm_to_px(width: int, height: int, f_mm: float) -> float:
    return float(f_mm) * math.hypot(float(width), float(height)) / math.hypot(36.0, 24.0)


def focal_length_px_to_mm(width: int, height: int, f_px: float) -> float:
    return float(f_px) * math.hypot(36.0, 24.0) / math.hypot(float(width), float(height))


def _normalize_imagenet(images_bhwc: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Convert ComfyUI IMAGE (T, H, W, 3) in [0, 1] -> ImageNet-normalized (T, 3, H, W) fp32."""
    x = images_bhwc[..., :3].to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def _quantile_sub(x: torch.Tensor, q: float) -> torch.Tensor:
    flat = x.reshape(-1)
    lim = 1 << 20
    if flat.numel() > lim:
        flat = flat[:: flat.numel() // lim + 1]
    return torch.quantile(flat, q)


def normalize_depth_for_display(
    inv_depth: torch.Tensor,
    metric_depth: torch.Tensor | None,
    mode: str = "video",
    min_depth_m: float = 0.1,
    max_depth_m: float = 100.0,
    clip_percentile: float = 0.0,
) -> torch.Tensor:
    """Normalize depth to [0, 1] with near = 1 (bright), far = 0 (dark)."""
    inv = inv_depth.float()
    if mode == "none":
        return inv.clamp(0.0, 1.0)

    if mode == "metric_range":
        if metric_depth is None:
            # Fallback to inverse depth range if no focal length / metric depth available
            lo, hi = inv.min(), inv.max()
            return ((inv - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0)
        lo_m = max(float(min_depth_m), 1e-4)
        hi_m = max(float(max_depth_m), lo_m + 1e-4)
        inv_near = 1.0 / lo_m
        inv_far = 1.0 / hi_m
        inv_m = 1.0 / metric_depth.float().clamp(min=lo_m, max=hi_m)
        return ((inv_m - inv_far) / (inv_near - inv_far)).clamp(0.0, 1.0)

    if mode == "video":
        valid = inv[torch.isfinite(inv)]
        if valid.numel() == 0:
            return torch.zeros_like(inv)
        if clip_percentile > 0.0:
            p = min(max(float(clip_percentile) / 100.0, 0.0), 0.25)
            lo = _quantile_sub(valid, p)
            hi = _quantile_sub(valid, 1.0 - p)
        else:
            lo, hi = valid.min(), valid.max()
        return ((inv - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0)

    if mode == "frame":
        out = []
        for i in range(inv.shape[0]):
            f = inv[i]
            valid = f[torch.isfinite(f)]
            if valid.numel() == 0:
                out.append(torch.zeros_like(f))
                continue
            if clip_percentile > 0.0:
                p = min(max(float(clip_percentile) / 100.0, 0.0), 0.25)
                lo = _quantile_sub(valid, p)
                hi = _quantile_sub(valid, 1.0 - p)
            else:
                lo, hi = valid.min(), valid.max()
            out.append(((f - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0))
        return torch.stack(out, dim=0)

    raise ValueError(f"Unknown normalize mode: {mode}")


class DepthPro2Model:
    """ComfyUI ModelPatcher-backed wrapper around DepthPro2."""

    def __init__(self, checkpoint_path: str, fov_checkpoint_path: str | None = None, load_fov: bool = True, dtype: str = "auto"):
        self.checkpoint_path = checkpoint_path
        self.fov_checkpoint_path = fov_checkpoint_path
        self.load_device = comfy.model_management.get_torch_device()
        self.offload_device = comfy.model_management.unet_offload_device()
        self.dtype = _resolve_dtype(dtype, self.load_device)

        logger.info("Loading Apple Depth Pro 2 checkpoint from %s (dtype=%s)", checkpoint_path, self.dtype)
        sd = dict(comfy.utils.load_torch_file(checkpoint_path, safe_load=True))

        if load_fov and fov_checkpoint_path is not None:
            fov_sd = comfy.utils.load_torch_file(fov_checkpoint_path, safe_load=True)
            for k, v in fov_sd.items():
                key = k if k.startswith("fov.") else f"fov.{k}"
                sd[key] = v
            del fov_sd
        elif not load_fov:
            sd = {k: v for k, v in sd.items() if not k.startswith("fov.")}

        self.arch = detect_arch_from_state_dict(sd)
        has_fov = self.arch.has_fov and load_fov
        logger.info("Detected %s (dim=%d, depth=%d, swiglu=%s, fov=%s)", self.arch.name, self.arch.embed_dim, self.arch.depth, self.arch.use_swiglu, has_fov)

        model = DepthPro2(self.arch, with_fov=has_fov, dtype=self.dtype, device=self.offload_device, operations=comfy.ops.manual_cast)
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=False)
        del sd
        if missing:
            raise RuntimeError(f"Depth Pro 2 checkpoint is missing required keys: {missing[:10]}")
        if unexpected:
            logger.debug("Ignored %d unexpected keys in Depth Pro 2 checkpoint (e.g. %s)", len(unexpected), unexpected[:5])

        model.eval().to(device=self.offload_device, dtype=self.dtype)
        self.model = model
        self.patcher = comfy.model_patcher.ModelPatcher(
            self.model,
            load_device=self.load_device,
            offload_device=self.offload_device,
        )

    @torch.no_grad()
    def infer(
        self,
        images: torch.Tensor,
        mode: str = "video_buffered",
        window: int = 16,
        overlap: int = 4,
        focal_length_mm: float = 0.0,
        max_depth_m: float = 100.0,
    ) -> dict[str, Any]:
        """Run Depth Pro 2 on a ComfyUI IMAGE batch (T, H, W, 3) in [0, 1].

        Returns dict with:
            inverse_depth: (T, H, W) fp32 on CPU
            metric_depth:  (T, H, W) fp32 in meters on CPU (clamped to max_depth_m; None if no FoV/focal)
            focal_length_px: float (0.0 if unknown)
            fov_deg: float (vertical FOV in degrees, 0.0 if unknown)
        """
        T, H, W, _ = images.shape
        # Reserve activation headroom scaled to spatial resolution & window
        est_act = min(8 * 1024 * 1024 * 1024, max(1024 * 1024 * 1024, H * W * min(T, window) * 160))
        comfy.model_management.load_models_gpu([self.patcher], memory_required=est_act)
        device = self.load_device

        f_px_user = focal_length_mm_to_px(W, H, focal_length_mm) if focal_length_mm > 0.0 else None

        inv_list: list[torch.Tensor] = []
        depth_list: list[torch.Tensor] = []
        f_px_out: float | None = None

        if mode == "independent_images" or T == 1:
            pbar = comfy.utils.ProgressBar(T) if T > 1 else None
            for i in range(T):
                comfy.model_management.throw_exception_if_processing_interrupted()
                x = _normalize_imagenet(images[i : i + 1], device)
                inv = self.model.predict_inverse_depth(x, compute_dtype=self.dtype)[0]
                if f_px_user is not None:
                    f_t = torch.tensor(f_px_user, device=device, dtype=torch.float32)
                elif self.model.fov is not None:
                    f_t = self.model.fov.focal_length_px(x, compute_dtype=self.dtype)
                else:
                    f_t = None

                inv_list.append(inv.float().cpu())
                if f_t is not None:
                    d = (f_t / (float(W) * inv.float().clamp_min(1e-8))).clamp(min=0.0, max=float(max_depth_m))
                    depth_list.append(d.cpu())
                    if f_px_out is None:
                        f_px_out = float(f_t.item())
                if pbar is not None:
                    pbar.update(1)
        else:
            stream_mode = "unbuffered" if mode == "video_unbuffered" else "buffered"
            eff_window = max(1, min(int(window), T))
            eff_overlap = min(int(overlap), eff_window - 1) if stream_mode == "buffered" else 0

            # Look-ahead focal length estimate over the first window (matches Apple's infer_video)
            f_t: torch.Tensor | None = None
            if f_px_user is not None:
                f_t = torch.tensor(f_px_user, device=device, dtype=torch.float32)
            elif self.model.fov is not None:
                head = _normalize_imagenet(images[:eff_window], device)
                f_t = self.model.fov.focal_length_px(head, compute_dtype=self.dtype)
                del head

            stream = DepthStream(
                self.model,
                window=eff_window,
                overlap=eff_overlap,
                f_px=f_t,
                mode=stream_mode,
                compute_dtype=self.dtype,
            )
            pbar = comfy.utils.ProgressBar(T)

            def _collect(preds: list[dict[str, torch.Tensor | None]]) -> None:
                nonlocal f_px_out
                for pred in preds:
                    inv_f = pred["inverse_depth"].float()
                    inv_list.append(inv_f.cpu())
                    if pred["depth"] is not None:
                        d_f = torch.nan_to_num(pred["depth"].float(), nan=float(max_depth_m), posinf=float(max_depth_m))
                        depth_list.append(d_f.clamp(min=0.0, max=float(max_depth_m)).cpu())
                    if f_px_out is None and pred["focallength_px"] is not None:
                        f_px_out = float(pred["focallength_px"].item())
                    pbar.update(1)

            for i in range(T):
                comfy.model_management.throw_exception_if_processing_interrupted()
                frame = _normalize_imagenet(images[i : i + 1], device)[0]
                _collect(stream.step(frame))
            _collect(stream.flush())

        inv_all = torch.stack(inv_list, dim=0)
        depth_all = torch.stack(depth_list, dim=0) if len(depth_list) == T else None
        f_val = float(f_px_out) if f_px_out is not None else 0.0
        f_mm = focal_length_px_to_mm(W, H, f_val) if f_val > 0.0 else 0.0
        fov_deg = math.degrees(2.0 * math.atan((min(W, H) * 0.5) / f_val)) if f_val > 0.0 else 0.0

        return {
            "inverse_depth": inv_all,
            "metric_depth": depth_all,
            "focal_length_px": f_val,
            "focal_length_mm": f_mm,
            "fov_deg": fov_deg,
        }


def _load_fov_state_dict(checkpoint_path: str) -> dict[str, torch.Tensor]:
    """Load standalone FoV weights (or extract only `fov.*` from a bundled Depth Pro 2 checkpoint)."""
    if checkpoint_path.endswith(".safetensors"):
        from safetensors import safe_open

        sd: dict[str, torch.Tensor] = {}
        with safe_open(checkpoint_path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            has_prefix = any(k.startswith("fov.") for k in keys)
            for k in keys:
                if has_prefix:
                    if k.startswith("fov."):
                        sd[k[4:]] = f.get_tensor(k)
                else:
                    sd[k] = f.get_tensor(k)
        return sd

    raw = comfy.utils.load_torch_file(checkpoint_path, safe_load=True)
    if any(k.startswith("fov.") for k in raw):
        return {k[4:]: v for k, v in raw.items() if k.startswith("fov.")}
    return dict(raw)


class DepthPro2FoVModel:
    """Lightweight standalone ComfyUI ModelPatcher wrapper for Apple Depth Pro 2's FoV estimator (~45 MB)."""

    def __init__(self, checkpoint_path: str, dtype: str = "auto"):
        self.checkpoint_path = checkpoint_path
        self.load_device = comfy.model_management.get_torch_device()
        self.offload_device = comfy.model_management.unet_offload_device()
        self.dtype = _resolve_dtype(dtype, self.load_device)

        logger.info("Loading Apple Depth Pro 2 FoV model from %s (dtype=%s)", checkpoint_path, self.dtype)
        sd = _load_fov_state_dict(checkpoint_path)
        if not sd or "head.out.weight" not in sd:
            raise ValueError(
                f"Checkpoint '{checkpoint_path}' does not contain Depth Pro 2 FoV weights "
                "(expected depthpro2_focal_bf16.safetensors or a bundled Depth Pro 2 file)."
            )

        model = FOVEstimator(dtype=self.dtype, device=self.offload_device, operations=comfy.ops.manual_cast)
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=False)
        del sd
        if missing:
            raise RuntimeError(f"Depth Pro 2 FoV checkpoint is missing required keys: {missing[:10]}")
        if unexpected:
            logger.debug("Ignored %d unexpected keys in Depth Pro 2 FoV checkpoint", len(unexpected))

        model.eval().to(device=self.offload_device, dtype=self.dtype)
        self.model = model
        self.patcher = comfy.model_patcher.ModelPatcher(
            self.model,
            load_device=self.load_device,
            offload_device=self.offload_device,
        )

    @torch.no_grad()
    def estimate(self, images: torch.Tensor, max_frames: int = 16) -> dict[str, float]:
        """Estimate camera focal length & FoV for an image or video batch (T, H, W, 3) in [0, 1]."""
        comfy.model_management.load_models_gpu([self.patcher], memory_required=256 * 1024 * 1024)
        device = self.load_device
        T, H, W, _ = images.shape
        n = min(T, max(1, int(max_frames)))
        x = _normalize_imagenet(images[:n], device)
        fov_hv = self.model(x, compute_dtype=self.dtype)  # (n, 2): [hfov_deg, vfov_deg]
        hfov_deg, vfov_deg = fov_hv.median(dim=0).values.tolist()
        f_px = float(median_focal_length_px(fov_hv, H, W).item())
        f_mm = focal_length_px_to_mm(W, H, f_px)
        fov_short = math.degrees(2.0 * math.atan((min(W, H) * 0.5) / f_px))
        return {
            "focal_length_mm": f_mm,
            "focal_length_px": f_px,
            "fov_deg": fov_short,
            "hfov_deg": float(hfov_deg),
            "vfov_deg": float(vfov_deg),
        }
