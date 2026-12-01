"""Convert Apple Depth Pro 2 .pt checkpoints into self-contained ComfyUI .safetensors files.

Optionally bundles Apple's shared depthpro2-fov checkpoint under the `fov.` prefix so each
model loads as a single file from ComfyUI/models/geometry_estimation/.

Usage:
    python scripts/convert.py --input depthpro2-h-eivtm5w7m5.pt --fov depthpro2-fov-ew55zg4kq7.pt \
        --output ComfyUI/models/geometry_estimation/depthpro2_h_bf16.safetensors --dtype bf16
"""

from __future__ import annotations

import argparse
import os

import torch
from safetensors.torch import save_file

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def main():
    ap = argparse.ArgumentParser(description="Convert Apple Depth Pro 2 .pt weights to ComfyUI .safetensors.")
    ap.add_argument("--input", "-i", required=True, help="Path to depthpro2-{s,b,l,h}-*.pt")
    ap.add_argument("--fov", "-f", default=None, help="Optional path to depthpro2-fov-*.pt to bundle under fov.*")
    ap.add_argument("--output", "-o", required=True, help="Output .safetensors path")
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16", help="Target weight dtype (Apple default: bf16)")
    args = ap.parse_args()

    dt = DTYPES[args.dtype]
    sd = torch.load(args.input, map_location="cpu", weights_only=True)
    out: dict[str, torch.Tensor] = {k: v.to(dtype=dt).contiguous() for k, v in sd.items()}

    bundled_fov = False
    if args.fov is not None:
        fov_sd = torch.load(args.fov, map_location="cpu", weights_only=True)
        for k, v in fov_sd.items():
            key = k if k.startswith("fov.") else f"fov.{k}"
            out[key] = v.to(dtype=dt).contiguous()
        bundled_fov = True

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_file(
        out,
        args.output,
        metadata={
            "format": "pt",
            "source": "apple-aiml-research/ml-depth-pro-2",
            "dtype": args.dtype,
            "bundled_fov": str(bundled_fov).lower(),
        },
    )
    sz_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Wrote {args.output} ({len(out)} tensors, bundled_fov={bundled_fov}, {sz_mb:.1f} MB, dtype={args.dtype})")


if __name__ == "__main__":
    main()
