"""Headless end-to-end GPU test of ComfyUI-AppleDepthPro2 V3 nodes (single image + video).

Usage:
    <comfy>/.venv/bin/python tests/e2e.py --comfy <ComfyUI> --ckpt <depthpro2_s_bf16.safetensors> \
        --image <example.jpg> --out <dir>
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageOps


def _save_img(t: torch.Tensor, path: str) -> None:
    arr = (t.float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    args = ap.parse_args()

    pack_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, args.comfy)
    sys.path.insert(0, os.path.dirname(pack_root))
    sys.argv = [sys.argv[0]]

    import server

    class _DummySrv:
        def __getattr__(self, _n):
            return lambda *a, **k: None

    server.PromptServer.instance = _DummySrv()

    import comfy.model_management

    pack = importlib.import_module(os.path.basename(pack_root))
    ext = asyncio.run(pack.comfy_entrypoint())
    node_list = asyncio.run(ext.get_node_list())
    node_ids = [n.define_schema().node_id for n in node_list]
    print("Registered V3 nodes:", node_ids)
    assert node_ids == [
        "AppleDepthPro2_LoadModel",
        "AppleDepthPro2_Infer",
        "AppleDepthPro2_LoadFoVModel",
        "AppleDepthPro2_EstimateFoV",
    ]

    LoadModel = pack.apple_depth_pro_2.nodes.LoadDepthPro2Model
    Infer = pack.apple_depth_pro_2.nodes.DepthPro2Infer
    LoadFoV = pack.apple_depth_pro_2.nodes.LoadDepthPro2FoVModel
    EstimateFoV = pack.apple_depth_pro_2.nodes.DepthPro2EstimateFoV

    os.makedirs(args.out, exist_ok=True)
    pil = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    img_np = np.asarray(pil, dtype=np.float32) / 255.0
    image = torch.from_numpy(img_np)[None]

    with torch.inference_mode():
        t0 = time.time()
        (model,) = LoadModel.execute(args.ckpt, dtype=args.dtype, fov_model="bundled").args
        print(f"Loaded {model.arch.name} in {time.time() - t0:.2f}s (dtype={model.dtype}, fov={model.model.fov is not None})")

        # 1. Single image (turbo + grayscale)
        t0 = time.time()
        depth_turbo, metric_d, f_px, fov_deg, f_mm = Infer.execute(
            model, image, mode="video_buffered", window=16, overlap=4,
            normalize="video", colormap="turbo", invert=False,
        ).args
        torch.cuda.synchronize()
        print(f"Single image {image.shape[2]}x{image.shape[1]}: {time.time() - t0:.3f}s, f_px={f_px:.1f}, f_mm={f_mm:.1f}mm, fov={fov_deg:.2f} deg, depth range=[{float(metric_d.min()):.2f}m, {float(metric_d.max()):.2f}m]")
        _save_img(torch.cat((image[0], depth_turbo[0].cpu()), dim=1), os.path.join(args.out, "image_depth_turbo.png"))

        depth_gray, _, _, _, _ = Infer.execute(
            model, image, mode="video_buffered", window=16, overlap=4,
            normalize="video", colormap="grayscale", invert=False,
        ).args
        _save_img(depth_gray[0].cpu(), os.path.join(args.out, "image_depth_gray.png"))

        # 2. Standalone FoV estimator (also works by extracting fov.* from a bundled checkpoint!)
        t0 = time.time()
        (fov_m,) = LoadFoV.execute(args.ckpt, dtype=args.dtype).args
        est_mm, est_px, est_fov, est_hfov, est_vfov = EstimateFoV.execute(fov_m, image, max_frames=16).args
        torch.cuda.synchronize()
        print(f"Standalone FoV: {time.time() - t0:.3f}s -> {est_mm:.2f}mm ({est_px:.1f}px, fov={est_fov:.2f} deg, H={est_hfov:.2f}, V={est_vfov:.2f})")
        assert abs(est_px - f_px) < 1e-2 and abs(est_mm - f_mm) < 1e-2

        # 3. Multi-frame video (buffered & unbuffered KV-cache)
        small = pil.copy()
        small.thumbnail((640, 640))
        s_np = np.asarray(small, dtype=np.float32) / 255.0
        vid = torch.stack([torch.from_numpy(np.roll(s_np, shift=i * 6, axis=1)) for i in range(10)], dim=0)

        for vmode in ("video_buffered", "video_unbuffered", "independent_images"):
            t0 = time.time()
            v_depth, v_metric, vf_px, vfov, vf_mm = Infer.execute(
                model, vid, mode=vmode, window=6, overlap=2,
                normalize="video", colormap="turbo", invert=False,
            ).args
            torch.cuda.synchronize()
            print(f"10-frame {vmode:18s} ({vid.shape[2]}x{vid.shape[1]}): {time.time() - t0:.3f}s, shape={tuple(v_depth.shape)}, f_px={vf_px:.1f}, f_mm={vf_mm:.1f}mm")
            assert v_depth.shape == vid.shape

        comfy.model_management.unload_all_models()
        print("E2E PASSED!")


if __name__ == "__main__":
    main()
