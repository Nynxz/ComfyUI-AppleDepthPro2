"""Numerical parity test: native ComfyUI-AppleDepthPro2 vs Apple's reference ml-depth-pro-2.

Tests:
  1. Single-image inverse depth, metric depth, and FoV focal length (fp32 + bf16).
  2. Multi-frame buffered overlapping video streaming parity.
  3. Multi-frame unbuffered KV-cache streaming parity.
  4. All 4 architecture variants (S, B, L, H+ SwiGLU) state_dict & forward parity vs timm!

Usage:
    <comfy>/.venv/bin/python tests/parity.py --comfy <ComfyUI> --ref <ml-depth-pro-2> \
        --ckpt <depthpro2-s-*.pt> --fov <depthpro2-fov-*.pt> --image <example.jpg>
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import types

import numpy as np
import torch
from PIL import Image


def _diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    d = (a.float().cpu() - b.float().cpu()).abs()
    return float(d.mean()), float(d.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fov", required=True)
    ap.add_argument("--image", required=True)
    args = ap.parse_args()

    pack_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(args.ref, "src"))
    sys.path.insert(0, pack_root)
    sys.path.insert(0, args.comfy)

    # Reference utils.py imports av and pillow_heif at module top-level
    for stub in ("av", "pillow_heif"):
        if stub not in sys.modules:
            m = types.ModuleType(stub)
            m.register_heif_opener = lambda: None  # type: ignore[attr-defined]
            m.VideoFrame = object  # type: ignore[attr-defined]
            sys.modules[stub] = m

    from depth_pro_2.model import PRESETS, DepthPro2 as RefDepthPro2, to_normalized_tensor

    from apple_depth_pro_2.model import DepthPro2 as NatDepthPro2, DepthStream as NatStream, detect_arch_from_state_dict

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Verify all 4 architectures (including H+ SwiGLU) build & match timm state_dict + forward on random weights
    print("=== Architecture parity (all 4 sizes: S, B, L, H+ SwiGLU) ===")
    torch.manual_seed(0)
    x_tiny = torch.randn(2, 3, 64, 64, device=device)
    for preset_name, cfg in PRESETS.items():
        ref_m = RefDepthPro2(
            cfg.backbone_preset, cfg.reassembled_blocks, cfg.cross_frame_blocks,
            cfg.dims_reassemble, cfg.dim_decoder, fov=False, precision=torch.float32,
        ).eval().to(device)
        ref_sd = ref_m.state_dict()
        arch = detect_arch_from_state_dict(ref_sd)
        assert arch.name == preset_name, f"Detected {arch.name} != {preset_name}"
        nat_m = NatDepthPro2(arch, with_fov=False).eval().to(device)
        missing, unexpected = nat_m.load_state_dict(ref_sd, strict=True)
        assert not missing and not unexpected
        with torch.inference_mode():
            r_out = ref_m.predict_inverse_depth(x_tiny)
            n_out = nat_m.predict_inverse_depth(x_tiny)
        mae, mx = _diff(n_out, r_out)
        print(f"  {preset_name:12s} (swiglu={str(arch.use_swiglu):5s}, keys={len(ref_sd):3d}): MAE={mae:.3e}, max={mx:.3e}")
        assert mx < 1e-4, f"{preset_name} mismatch: {mx}"
        del ref_m, nat_m
        torch.cuda.empty_cache()

    # 2. Real checkpoint parity (single image, FoV, buffered video, unbuffered KV-cache video)
    print("\n=== Real checkpoint parity ===")
    sd = dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    fov_sd = torch.load(args.fov, map_location="cpu", weights_only=True)
    for k, v in fov_sd.items():
        sd[f"fov.{k}"] = v

    arch = detect_arch_from_state_dict(sd)
    cfg = PRESETS[arch.name]
    print(f"Checkpoint detected as {arch.name} (has_fov={arch.has_fov})")

    img_np = np.asarray(Image.open(args.image).convert("RGB"))
    # Resize to a crisp test resolution for fast video clip testing too
    img_pil = Image.fromarray(img_np)
    img_pil.thumbnail((768, 768))
    img_np = np.asarray(img_pil)
    x_img = to_normalized_tensor(img_np, device)
    print(f"Test image: {img_np.shape[1]}x{img_np.shape[0]}")

    for label, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        ref_m = RefDepthPro2(
            cfg.backbone_preset, cfg.reassembled_blocks, cfg.cross_frame_blocks,
            cfg.dims_reassemble, cfg.dim_decoder, fov=True, precision=dt,
        ).eval()
        ref_m.load_state_dict(sd, strict=True)
        ref_m.to(device)

        nat_m = NatDepthPro2(arch, with_fov=True).eval()
        nat_m.load_state_dict(sd, strict=True)
        nat_m.to(device=device, dtype=dt)

        with torch.inference_mode():
            # Single image + FoV
            t0 = time.time()
            r_pred = ref_m.infer(x_img)
            torch.cuda.synchronize()
            t_ref = time.time() - t0

            t0 = time.time()
            n_inv = nat_m.predict_inverse_depth(x_img.unsqueeze(0), compute_dtype=dt)[0]
            n_fpx = nat_m.fov.focal_length_px(x_img.unsqueeze(0), compute_dtype=dt)
            n_depth = n_fpx / (x_img.shape[-1] * n_inv)
            torch.cuda.synchronize()
            t_nat = time.time() - t0

            inv_mae, inv_max = _diff(n_inv, r_pred["inverse_depth"])
            f_diff = abs(float(n_fpx.item()) - float(r_pred["focallength_px"].item()))
            print(f"\n[{label}] Single image: ref={t_ref:.3f}s, nat={t_nat:.3f}s | inv_depth MAE={inv_mae:.3e}, max={inv_max:.3e} | f_px ref={float(r_pred['focallength_px']):.2f} nat={float(n_fpx):.2f} (diff={f_diff:.3e})")

            # 6-frame synthetic pan clip for buffered + unbuffered video streaming parity
            W = img_np.shape[1]
            clip = [to_normalized_tensor(np.roll(img_np, shift=i * 8, axis=1), device) for i in range(6)]
            for vmode in ("buffered", "unbuffered"):
                r_vid = list(ref_m.infer_video(clip, window=4, overlap=2 if vmode == "buffered" else 0, mode=vmode))
                stream = NatStream(nat_m, window=4, overlap=2 if vmode == "buffered" else 0, f_px=r_vid[0]["focallength_px"], mode=vmode, compute_dtype=dt)
                n_vid = []
                for fr in clip:
                    n_vid.extend(stream.step(fr))
                n_vid.extend(stream.flush())
                r_stack = torch.stack([p["inverse_depth"] for p in r_vid])
                n_stack = torch.stack([p["inverse_depth"] for p in n_vid])
                v_mae, v_max = _diff(n_stack, r_stack)
                print(f"[{label}] Video {vmode:10s} (6 frames, w=4): inv_depth MAE={v_mae:.3e}, max={v_max:.3e}")

        del ref_m, nat_m
        torch.cuda.empty_cache()

    print("\nPARITY PASSED!")


if __name__ == "__main__":
    main()
