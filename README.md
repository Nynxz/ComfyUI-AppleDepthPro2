# ComfyUI-AppleDepthPro2

Native ComfyUI implementation of **[Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2)** (*Sharp and Temporally Consistent Metric Monocular Depth*): full-resolution, edge-sharp, temporally consistent metric depth estimation for both single images and videos directly inside ComfyUI.

- **Zero extra requirements.** Pure PyTorch & ComfyUI — no `timm`, `av`, `pillow-heif`, `matplotlib`, or `click`.
- **Native ComfyUI model & memory management.** Every layer uses `comfy.ops.manual_cast`, ComfyUI's `optimized_attention`, and `ModelPatcher` (`load_models_gpu`), so Depth Pro 2 offloads cleanly alongside image/video generation models and respects Cancel interrupts.
- **All four model sizes auto-detected.** Drop any S (24M), B (97M), L (334M), or H+ (872M, SwiGLU) `.safetensors` or `.pt` file into `ComfyUI/models/geometry_estimation/` — the loader detects the architecture and whether the FoV estimator is bundled automatically. No auto-downloading.
- **Image + video modes.** Supports single images, temporally consistent overlapping-window video (`video_buffered`), low-VRAM causal KV-cache streaming (`video_unbuffered`), and independent image batches (`independent_images`).

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Nynxz/ComfyUI-AppleDepthPro2
```

## Model Weights

Download the converted self-contained `bf16` `.safetensors` files (with FoV bundled) from **[nynxz/ml-depth-pro-2](https://huggingface.co/nynxz/ml-depth-pro-2)** and place them in ComfyUI's built-in `models/geometry_estimation/` folder (`extra_model_paths.yaml` is honored automatically).

| Model | Params | File (`models/geometry_estimation/`) | Size | Download |
|---|---|---|---|---|
| **S** (`depthpro2-s`) | 24M + FoV | `depthpro2_s_bf16.safetensors` | 91 MB | [nynxz/ml-depth-pro-2](https://huggingface.co/nynxz/ml-depth-pro-2) |
| **B** (`depthpro2-b`) | 97M + FoV | `depthpro2_b_bf16.safetensors` | 229 MB | [nynxz/ml-depth-pro-2](https://huggingface.co/nynxz/ml-depth-pro-2) |
| **L** (`depthpro2-l`) | 334M + FoV | `depthpro2_l_bf16.safetensors` | 682 MB | [nynxz/ml-depth-pro-2](https://huggingface.co/nynxz/ml-depth-pro-2) |
| **H+** (`depthpro2-h`) | 872M + FoV | `depthpro2_h_bf16.safetensors` | 1.71 GB | [nynxz/ml-depth-pro-2](https://huggingface.co/nynxz/ml-depth-pro-2) |
| **FoV** (standalone) | 24M | `depthpro2_focal_bf16.safetensors` | 45 MB | [nynxz/ml-depth-pro-2](https://huggingface.co/nynxz/ml-depth-pro-2) *(only needed with unbundled upstream checkpoints)* |

### Converting Apple's `.pt` Weights to Self-Contained `.safetensors`

`scripts/convert.py` converts any Depth Pro 2 size and bundles the shared FoV estimator into a single `.safetensors` file:

```bash
python scripts/convert.py \
  --input depthpro2-h-eivtm5w7m5.pt \
  --fov depthpro2-fov-ew55zg4kq7.pt \
  --output ComfyUI/models/geometry_estimation/depthpro2_h_bf16.safetensors \
  --dtype bf16
```

> **Model license note:** Apple's Depth Pro 2 weights are licensed under the Apple Machine Learning Research Model License Agreement (Research Purposes only). See [NOTICE](NOTICE) and Apple's `LICENSE_MODEL`.

## Nodes (`image/geometry estimation`)

### Load Apple Depth Pro 2 Model (`AppleDepthPro2_LoadModel`)
Loads any Depth Pro 2 checkpoint (`S`, `B`, `L`, `H+`) from `models/geometry_estimation/` into a `ModelPatcher`-managed `DEPTH_PRO_2_MODEL`.
- `dtype`: `auto` (`bf16` on GPU per Apple's paper, `fp32` on CPU), `bf16`, `fp16`, `fp32`. The inverse-depth head and FoV head always run in `fp32`.
- `fov_model` (advanced): `bundled` (uses `fov.*` inside the main checkpoint), `none` (skip FoV), or pick a separate FoV checkpoint file in `models/geometry_estimation/`.

### Apple Depth Pro 2 (`AppleDepthPro2_Infer`)
`DEPTH_PRO_2_MODEL` + `IMAGE` → `IMAGE` (`depth`), `MASK` (`metric_depth` in metres), `FLOAT` (`focal_length_px`), `FLOAT` (`fov_deg`), `FLOAT` (`focal_length_mm`)
- **`mode`**:
  - `video_buffered` — overlapping windows (`window` frames, `overlap` cross-fade) for steadiest video depth; single images run in one pass.
  - `video_unbuffered` — causal KV-cache streaming (lower peak VRAM on high-res videos).
  - `independent_images` — processes unrelated images in a batch independently with no cross-frame attention.
- **`normalize`**: `video` (consistent clip-wide inverse-depth scale), `frame` (per-frame), `metric_range` (maps `[min_depth_m, max_depth_m]` metres to `[1, 0]`), or `none`.
- **`colormap`**: `grayscale` or ComfyUI's native `turbo` colormap (`near = bright / warm`, flip with `invert`).
- **`focal_length_mm`** (advanced): `0` auto-estimates via Depth Pro 2's FoV head; set a 35mm-equivalent focal length to override.

### Load Apple Depth Pro 2 FoV Model (`AppleDepthPro2_LoadFoVModel`) & Estimate FoV (`AppleDepthPro2_EstimateFoV`)
Lightweight standalone focal-length / FoV estimation (~45 MB VRAM, ~4 ms) without loading a depth backbone:
- **Load Apple Depth Pro 2 FoV Model** loads `depthpro2_focal_bf16.safetensors` (or reads *only* the `fov.*` tensors from any bundled `depthpro2_*_bf16.safetensors` file without loading the depth weights).
- **Apple Depth Pro 2 Estimate FoV** (`DEPTH_PRO_2_FOV_MODEL` + `IMAGE` → `focal_length_mm`, `focal_length_px`, `fov_deg`, `hfov_deg`, `vfov_deg`).
- **Tip for `ComfyUI-AppleSharp`:** wire `focal_length_mm` straight into **Apple SHARP Image to Splat**'s `focal_length_mm` input so AI-generated or EXIF-less images get accurate metric perspective automatically!
